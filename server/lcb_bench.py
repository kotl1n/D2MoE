"""LiveCodeBench v6 (test6.jsonl, 2025 competitive programming) in FP8 E4M3FN:
  ONLY the two headline configs requested:
    1. dense-fp8       (Muse-Glimmer-1.5-30B, all LLM linears quantized to per-channel FP8 E4M3FN)
    2. upfirst-50-fp8  (Best D2MoE upfirst, 50% active neurons, rank=64, cascade=0.25, 2-bit fill, same FP8 weights)

Executes real Python unit tests (public + private, stdin + LeetCode functional) in isolated subprocesses.
Writes results incrementally to $D2MOE_ROOT/muse_lcb_fp8.json and appends dense FP8 KL to muse_all.jsonl.
"""
import base64
import collections
import concurrent.futures
import gc
import json
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import zlib

import torch

from common import build_data, evaluate as common_evaluate, reference as common_reference
from d2moe import blocks as B
from d2moe.convert import load_model, mlps_of
from evals import Benchmarks  # noqa: F401 (kept for consistent env import check)

t0 = time.time()
say = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)

ROOT = os.environ.get("D2MOE_ROOT", "/marimo/moe")
LCB_PATH = "/tmp/lcb_meta/test6.jsonl"
OUT_JSON = os.path.join(ROOT, "muse_lcb_fp8.json")
MUSE_JSONL = os.path.join(ROOT, "muse_all.jsonl")
H, N = 6656, 19968
RANK = 64
CASCADE = 0.25
FP8_MAX = 448.0  # torch.float8_e4m3fn max finite value


def quantize_model_fp8(model):
    """Per-channel symmetric FP8 E4M3FN simulated quantization of all LLM linear projections."""
    layers = model.model.language_model.layers
    count = 0
    with torch.no_grad():
        for layer in layers:
            attn = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
                mod = getattr(attn, name, None)
                if mod is not None and hasattr(mod, "weight"):
                    W = mod.weight.float()
                    scale = (W.abs().amax(1, keepdim=True).clamp_min(1e-12)) / FP8_MAX
                    q = (W / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale
                    mod.weight.copy_(q.to(mod.weight.dtype))
                    count += 1
            mlp = layer.mlp
            for name, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
                mod = getattr(mlp, name, None)
                if mod is not None and hasattr(mod, "weight"):
                    W = mod.weight.float()
                    scale = (W.abs().amax(dim, keepdim=True).clamp_min(1e-12)) / FP8_MAX
                    q = (W / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale
                    mod.weight.copy_(q.to(mod.weight.dtype))
                    count += 1
    say(f"Quantized {count} LLM linear layers to per-channel FP8 E4M3FN")
    return count


def load_results():
    if os.path.exists(OUT_JSON):
        try:
            return json.load(open(OUT_JSON))
        except Exception:
            pass
    return {"configs": {}, "meta": {"dataset": "livecodebench/code_generation_lite test6.jsonl",
                                    "precision": "FP8 E4M3FN per-channel", "n": 60, "seed": 42}}


def save_results(res):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, OUT_JSON)


def append_jsonl(row):
    with open(MUSE_JSONL, "a") as f:
        f.write(json.dumps(row) + "\n")


def load_existing_jsonl():
    rows = []
    if os.path.exists(MUSE_JSONL):
        for line in open(MUSE_JSONL):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def decode_tests(raw):
    try:
        return json.loads(raw)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def load_lcb_subset(n_per_diff=20, seed=42, max_tests=20):
    rows = [json.loads(l) for l in open(LCB_PATH)]
    by_diff = collections.defaultdict(list)
    for r in rows:
        try:
            pub = json.loads(r["public_test_cases"])
            priv = decode_tests(r["private_test_cases"])
            tests = (pub + priv)[:max_tests]
            if not tests:
                continue
            r["_tests"] = tests
            r["_meta"] = json.loads(r["metadata"]) if isinstance(r["metadata"], str) and r["metadata"].strip() else {}
            by_diff[r["difficulty"]].append(r)
        except Exception:
            continue
    rng = random.Random(seed)
    picked = []
    for diff in ("easy", "medium", "hard"):
        pool = list(by_diff[diff])
        rng.shuffle(pool)
        picked += pool[:n_per_diff]
    return picked


def extract_code(text):
    tail = text.split("to=user<|message|>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", tail, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for b in reversed(blocks):
            if b.strip():
                return b.strip()
    return tail.strip()


def norm_lines(s):
    return [line.rstrip() for line in s.strip().splitlines()]


_FUNC_HARNESS = """
import json, sys, math, re, collections, heapq, bisect, functools, itertools
from typing import *
from collections import *
from heapq import *
from bisect import *
from functools import *
from itertools import *
from math import *

{code}

def _run():
    tests = json.loads(sys.stdin.read())
    sol = Solution()
    fn = getattr(sol, {fn_name!r})
    for t in tests:
        raw_in = t["input"].strip()
        args = [json.loads(line) for line in raw_in.splitlines() if line.strip() != ""] if raw_in else []
        expected = json.loads(t["output"].strip())
        got = fn(*args)
        got_j = json.loads(json.dumps(got))
        exp_j = json.loads(json.dumps(expected))
        if got_j != exp_j:
            print(f"FAIL:{{got_j!r}}!={{exp_j!r}}")
            sys.exit(1)
    print("OK")

if __name__ == "__main__":
    _run()
"""


def grade_one(args):
    code, tests, fn_name, timeout_s = args
    if not code or len(code) < 5:
        return False, "no_code"
    if fn_name:
        script = _FUNC_HARNESS.format(code=code, fn_name=fn_name)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(script)
            path = tf.name
        try:
            p = subprocess.run(
                [sys.executable, path],
                input=json.dumps(tests),
                text=True,
                capture_output=True,
                timeout=timeout_s * 3,
            )
            if p.returncode == 0 and "OK" in p.stdout:
                return True, "ok"
            return False, (p.stdout or p.stderr)[:120].strip()
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as e:
            return False, str(e)[:120]
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code)
            path = tf.name
        try:
            for t in tests:
                p = subprocess.run(
                    [sys.executable, path],
                    input=t["input"],
                    text=True,
                    capture_output=True,
                    timeout=timeout_s,
                )
                if p.returncode != 0:
                    return False, f"re:{p.stderr[:80].strip()}"
                if norm_lines(p.stdout) != norm_lines(t["output"]):
                    return False, "wa"
            return True, "ok"
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as e:
            return False, str(e)[:120]
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass


def build_prompt(tok, r, effort="medium"):
    starter = r["starter_code"].strip()
    if starter:
        inst = (
            f"Solve the following programming problem in Python 3.\n\n"
            f"### Problem: {r['question_title']}\n{r['question_content']}\n\n"
            f"Use this exact starter code signature:\n```python\n{starter}\n```\n\n"
            f"Return your final complete Python solution inside a single ```python ... ``` code block."
        )
    else:
        inst = (
            f"Solve the following competitive programming problem in Python 3 (read from stdin, write to stdout).\n\n"
            f"### Problem: {r['question_title']}\n{r['question_content']}\n\n"
            f"Return your final complete Python solution inside a single ```python ... ``` code block."
        )
    return tok.apply_chat_template(
        [{"role": "user", "content": inst}],
        add_generation_prompt=True,
        tokenize=False,
        reasoning_effort=effort,
    )


def grader_selftest():
    ok1, m1 = grade_one(("print(int(input()) + 1)", [{"input": "5\n", "output": "6\n"}], None, 2.0))
    ok2, m2 = grade_one(("class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b\n",
                         [{"input": "2\n3", "output": "5"}], "add", 2.0))
    assert ok1 and ok2, f"Grader selftest failed: {ok1}/{m1}, {ok2}/{m2}"
    say("Grader selftest PASSED (stdin + functional)")


@torch.no_grad()
def run_lcb(model, tok, items, batch=15, max_new_tokens=2048, effort="medium"):
    tok.padding_side = "left"
    t_s = time.time()
    codes = []
    gen_toks = 0
    for i in range(0, len(items), batch):
        rows = items[i:i + batch]
        prompts = [build_prompt(tok, r, effort=effort) for r in rows]
        enc = tok(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=[200001, 200008],
            pad_token_id=200018,
        )
        new_ids = out[:, enc.input_ids.shape[1]:]
        for o in new_ids:
            o_nz = o[o != 200018]
            gen_toks += len(o_nz)
            codes.append(extract_code(tok.decode(o_nz)))
        say(f"  LCB generated {min(i + batch, len(items))}/{len(items)} ({time.time() - t_s:.0f}s)")

    jobs = [(c, r["_tests"], r["_meta"].get("func_name"), 3.0) for c, r in zip(codes, items)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        verdicts = list(ex.map(grade_one, jobs))

    hits = sum(1 for ok, _ in verdicts if ok)
    by_diff = collections.defaultdict(lambda: [0, 0])
    reasons = collections.Counter()
    details = []
    for r, (ok, reason) in zip(items, verdicts):
        by_diff[r["difficulty"]][0] += int(ok)
        by_diff[r["difficulty"]][1] += 1
        reasons[reason.split(":")[0]] += 1
        details.append({"id": r["question_id"], "diff": r["difficulty"], "ok": ok, "reason": reason[:40]})
    return dict(
        pass_at_1=hits / len(items),
        hits=hits,
        n=len(items),
        avg_gen_tokens=gen_toks / len(items),
        elapsed_s=time.time() - t_s,
        effort=effort,
        max_new_tokens=max_new_tokens,
        by_diff={k: {"acc": v[0] / v[1], "hits": v[0], "n": v[1]} for k, v in by_diff.items()},
        reasons=dict(reasons),
        details=details,
    )


def main():
    torch.manual_seed(0)
    grader_selftest()
    res = load_results()
    existing_jsonl = load_existing_jsonl()

    items = load_lcb_subset(n_per_diff=20, seed=42, max_tests=20)
    say(f"Loaded LiveCodeBench v6 subset: n={len(items)} "
        f"({collections.Counter(r['difficulty'] for r in items)}, "
        f"{collections.Counter(r['platform'] for r in items)})")

    say("Loading Muse-Glimmer-1.5-30B + LoRA (vision dropped)...")
    model, tok = load_model(
        f"{ROOT}/base", device="cuda", dtype=torch.bfloat16,
        lora=f"{ROOT}/lora/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf",
    )
    lm, head = model.model.language_model, model.lm_head
    mlps = mlps_of(model)
    L = len(mlps)

    # Reference log-probs BEFORE FP8 quantization
    data = build_data(tok)
    test = data["test"]
    ref = common_reference(lm, head, {k: v[:2] for k, v in test.items()})

    # Quantize all LLM linear layers to per-channel FP8 E4M3FN
    n_q = quantize_model_fp8(model)
    ev_dense_fp8 = common_evaluate(lm, head, test, ref, nchunks=2)["avg"]
    res["meta"]["dense_fp8_kl_vs_bf16"] = ev_dense_fp8["kl"]
    res["meta"]["dense_fp8_top1_vs_bf16"] = ev_dense_fp8["top1"]
    res["meta"]["quantized_layers"] = n_q
    save_results(res)
    say(f"dense-fp8 KL vs BF16 = {ev_dense_fp8['kl']:.4f}, top1 = {ev_dense_fp8['top1']:.4f}")
    if not any(r.get("weights") == "fp8" and r.get("router") == "-" for r in existing_jsonl):
        append_jsonl(dict(router="-", active=1.0, weights="fp8", kl=ev_dense_fp8["kl"], top1=ev_dense_fp8["top1"]))

    routers = torch.load(os.path.join(ROOT, "routers_all.pt"), map_location="cpu", weights_only=False)
    bases = torch.load(os.path.join(ROOT, "bases_all.pt"), map_location="cpu", weights_only=False)
    alloc_up = json.load(open(os.path.join(ROOT, "alloc_upfirst.json")))
    flat = [dict(perm=torch.arange(N), n_core=0, n_blocks=N, block=1)] * L

    def make_patch_50():
        return B.BlockPatch(
            mlps, flat, routers, bases=bases, name="n1",
            router="upfirst", rank=RANK, comp="int2", tail=256,
            eps=alloc_up["0.5"], cascade=CASCADE, beta=0.1,
        )

    # 1. dense-fp8
    if "dense-fp8" not in res["configs"]:
        say("Running LiveCodeBench v6 [dense-fp8]...")
        r = run_lcb(model, tok, items, batch=15, max_new_tokens=2048, effort="medium")
        r["used"] = 1.0
        r["kl_vs_bf16"] = ev_dense_fp8["kl"]
        r["top1_vs_bf16"] = ev_dense_fp8["top1"]
        res["configs"]["dense-fp8"] = r
        save_results(res)
        say(f"DONE LCB [dense-fp8]: pass@1={r['pass_at_1']*100:.1f}% ({r['hits']}/{r['n']}) "
            f"easy={r['by_diff']['easy']['acc']*100:.0f}% med={r['by_diff']['medium']['acc']*100:.0f}% "
            f"hard={r['by_diff']['hard']['acc']*100:.0f}% avg_tok={r['avg_gen_tokens']:.0f} "
            f"({r['elapsed_s']:.0f}s) reasons={r['reasons']}")
        gc.collect()
        torch.cuda.empty_cache()

    # 2. upfirst-50-fp8
    if "upfirst-50-fp8" not in res["configs"]:
        say("Running LiveCodeBench v6 [upfirst-50-fp8]...")
        p = make_patch_50()
        with p:
            ev_up_fp8 = common_evaluate(lm, head, test, ref, nchunks=2)["avg"]
            r = run_lcb(model, tok, items, batch=15, max_new_tokens=2048, effort="medium")
            used = sum(p.used) / len(p.used)
        r["used"] = used
        r["kl_vs_bf16"] = ev_up_fp8["kl"]
        r["top1_vs_bf16"] = ev_up_fp8["top1"]
        r["traffic_vs_dense_fp8"] = p.traffic(used, down_bits=8)
        res["configs"]["upfirst-50-fp8"] = r
        save_results(res)
        say(f"DONE LCB [upfirst-50-fp8]: pass@1={r['pass_at_1']*100:.1f}% ({r['hits']}/{r['n']}) "
            f"easy={r['by_diff']['easy']['acc']*100:.0f}% med={r['by_diff']['medium']['acc']*100:.0f}% "
            f"hard={r['by_diff']['hard']['acc']*100:.0f}% avg_tok={r['avg_gen_tokens']:.0f} "
            f"used={used:.3f} kl={ev_up_fp8['kl']:.4f} ({r['elapsed_s']:.0f}s) reasons={r['reasons']}")
        if not any(x.get("tag") == "upfirst-fp8" and abs(x.get("active", 0) - 0.5) < 0.01 for x in existing_jsonl):
            append_jsonl(dict(
                router="upfirst", active=0.5, rank=RANK, cascade=CASCADE,
                tag="upfirst-fp8", kl=ev_up_fp8["kl"], top1=ev_up_fp8["top1"],
                used=used, traffic=p.traffic(used, down_bits=8),
                lcb_v6=r["pass_at_1"],
            ))

    say("LCB_FP8_DONE")


if __name__ == "__main__":
    main()
