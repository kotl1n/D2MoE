"""Small-model laboratory for block-sparse conversion (runs on CPU).

    python lab.py /home/user/models/qwen3-0.6b --cache /home/user/cache/qwen3 --out results.jsonl --plan main
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D                                   # noqa: E402
from d2moe import blocks as B                      # noqa: E402

t0 = time.time()


def say(*a):
    print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)


class Lab:
    def __init__(self, model_dir, cache, threads=4):
        torch.set_num_threads(threads)
        torch.set_grad_enabled(False)
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
        self.base = self.model.model
        self.mlps = [l.mlp for l in self.base.layers]
        self.N, self.H = self.mlps[0].gate_proj.weight.shape
        self.data = D.build(self.tok)
        self.fwd = lambda row: self.base(input_ids=row[None], use_cache=False)
        self.ref = {k: [self.hidden(r) for r in v] for k, v in self.data["test"].items()}
        self.vref = [self.hidden(r) for r in self.data["val"]]
        self.arc = D.arc(200)
        self.gsm = D.gsm(40)

    # ------------------------------------------------------------ calibration (cached on disk)
    def cached(self, name, make):
        path = self.cache / f"{name}.pt"
        if path.exists():
            return torch.load(path, weights_only=False)
        obj = make()
        torch.save(obj, path)
        say("built", name)
        return obj

    def prepare(self, sizes, ranks=(64, 256), comp_rank=128, comp_out=128, core_frac=0.13, core_dim=64,
                regressions=True):
        calib = self.data["calib"]
        stats = self.cached("stats", lambda: B.collect_stats(self.fwd, self.mlps, calib, sample=4096))
        self.stats = stats
        self.routers = self.cached("routers_tc", lambda: [B.fit_sketch_router(m, s, 512) for m, s in zip(self.mlps, stats)])
        self.bases = self.cached("bases", lambda: [B.output_basis(s, "cpu", 256) for s in stats])
        self.layouts = self.cached(f"layouts_{'-'.join(sizes)}", lambda: {
            name: [B.make_layout(s, bs, core_frac, "cpu") for s in stats] for name, bs in sizes.items()})
        self.fits = None
        if regressions:
            fit_names = [n for n, bs in sizes.items() if bs > 1]
            self.fits = self.cached("fits", lambda: B.fit_regressions(
                self.fwd, self.mlps, self.data["reg"], {n: self.layouts[n] for n in fit_names}, self.routers, self.bases,
                energy_ranks=ranks, comp_rank=comp_rank, comp_out=comp_out, core_dim=core_dim))
        self.comp_rank, self.comp_out = comp_rank, comp_out

    # ------------------------------------------------------------ metrics
    def hidden(self, row):
        return self.base(input_ids=row[None], use_cache=False).last_hidden_state[0]

    def kl(self, rows, refs):
        kl = agree = n = 0
        for row, ref in zip(rows, refs):
            lp = F.log_softmax(self.model.lm_head(self.hidden(row)), -1)
            r = F.log_softmax(self.model.lm_head(ref), -1)
            kl += (r.exp() * (r - lp)).sum().item()
            agree += (lp.argmax(-1) == r.argmax(-1)).sum().item()
            n += len(row)
        return kl / n, agree / n

    def test_kl(self):
        res = {k: self.kl(self.data["test"][k], self.ref[k]) for k in self.ref}
        return (sum(v[0] for v in res.values()) / len(res), sum(v[1] for v in res.values()) / len(res),
                {k: v[0] for k, v in res.items()})

    def chat(self, text):
        try:
            return self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                                tokenize=False, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                                tokenize=False)

    def left_pad(self, prompts):
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        return self.tok(prompts, add_special_tokens=False, return_tensors="pt", padding=True)

    def run_arc(self, batch=8):
        letters = [self.tok.encode(c, add_special_tokens=False)[0] for c in "ABCDE"]
        order = sorted(range(len(self.arc)), key=lambda i: len(self.arc[i]["question"]))
        hit = 0
        for s in range(0, len(order), batch):
            rows = [self.arc[i] for i in order[s:s + batch]]
            prompts = [self.chat(r["question"] + "\n\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCDE", r["options"]))
                                 + "\n\nAnswer with the letter only.") for r in rows]
            enc = self.left_pad(prompts)
            logits = self.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1]
            for r, z in zip(rows, logits):
                hit += int(z[letters[: len(r["options"])]].argmax()) == r["answer"]
        return hit / len(self.arc)

    def run_gsm(self, n=40, batch=10, max_new=512):
        hit = 0
        rows = self.gsm[:n]
        for s in range(0, len(rows), batch):
            part = rows[s:s + batch]
            enc = self.left_pad([self.chat(r["question"] + "\nEnd your reply with 'Answer: <number>'.") for r in part])
            out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.pad_token_id)
            for r, o in zip(part, out[:, enc.input_ids.shape[1]:]):
                text = self.tok.decode(o, skip_special_tokens=True).replace(",", "")
                found = re.findall(r"Answer:\D{0,8}?(-?\d+(?:\.\d+)?)", text) or re.findall(r"-?\d+(?:\.\d+)?", text)
                hit += bool(found) and float(found[-1]) == r["answer"]
        return hit / len(rows)

    # ------------------------------------------------------------ configurations
    def frac_for(self, layout, active):
        lay = self.layouts[layout][0]
        return max(0.0, min(1.0, (active * self.N - lay["n_core"]) / (lay["n_blocks"] * lay["block"])))

    def patch(self, cfg, **extra):
        kw = dict(name=cfg["layout"], router=cfg["router"], rank=cfg.get("rank", self.H), comp=cfg.get("comp", "none"),
                  bases=self.bases, fits=self.fits, comp_rank=self.comp_rank, comp_out=self.comp_out,
                  tail=cfg.get("tail", 256), target=cfg.get("target", "log"), core=cfg.get("core", False),
                  unc=cfg.get("unc", 0.3), score=cfg.get("score", "bayes"), cascade=cfg.get("cascade", 0.0))
        if "eps" not in extra:
            kw["frac"] = self.frac_for(cfg["layout"], cfg["active"])
        return B.BlockPatch(self.mlps, self.layouts[cfg["layout"]], self.routers, **kw, **extra)

    def evaluate(self, cfg, arc=True, gsm=False, **extra):
        start = time.time()
        p = self.patch(cfg, **extra)
        with p:
            kl, top1, by = self.test_kl()
            res = dict(cfg, kl=kl, top1=top1, kl_by=by, used=sum(p.used) / len(p.used))
            if arc:
                res["arc"] = self.run_arc()
            if gsm:
                res["gsm8k"] = self.run_gsm()
            res["cost"] = p.cost(self.H, self.N, res["used"])
        res["sec"] = round(time.time() - start, 1)
        return res

    def dense(self, gsm=True, arc=True):
        res = dict(layout="dense", router="-", active=1.0, kl=0.0, top1=1.0, used=1.0, cost=1.0)
        if arc:
            res["arc"] = self.run_arc()
        if gsm:
            res["gsm8k"] = self.run_gsm()
        return res

    def allocate(self, cfg, targets, grid=(0.3, 0.1, 0.03, 0.008)):
        """Per-layer budgets: greedy on the KL sensitivity of each layer (val chunks)."""
        sens = []
        for i in range(len(self.mlps)):
            row = []
            for e in grid:
                p = self.patch(cfg, eps=[e if j == i else 0.0 for j in range(len(self.mlps))], only={i})
                with p:
                    kl, _ = self.kl(self.data["val"], self.vref)
                row.append((sum(p.used) / len(p.used), kl))
            sens.append(row)
        out = {}
        for target in targets:
            lo, hi = 1e-9, 1e3
            for _ in range(70):
                lam = (lo * hi) ** 0.5
                ch = [min([(1.0, 0.0, 0.0)] + [(u, k, e) for (u, k), e in zip(row, grid)],
                          key=lambda c: c[1] + lam * c[0]) for row in sens]
                if sum(c[0] for c in ch) / len(ch) > target:
                    lo = lam
                else:
                    hi = lam
            out[target] = [c[2] for c in ch]
        return out


def cfg(layout, router, active, comp="none", **extra):
    return dict(layout=layout, router=router, active=active, comp=comp, **extra)


# Qwen3-0.6B: hidden 1024, FFN 3072.  "e4"/"e6" mimic 4 or 6 large experts, "n1" is single neurons.
SIZES = {"e4": 668, "e6": 445, "b256": 256, "b64": 64, "b16": 16, "n1": 1}


def plan_main(lab):
    """Which granularity, which router, which compensation."""
    for a in (0.6, 0.78):
        for lay in ("e4", "e6", "b256", "b64", "b16", "n1"):
            yield cfg(lay, "oracle", a)
        for lay in ("e4", "e6", "b256", "b64", "b16"):
            yield cfg(lay, "sketch", a, "tail")
            yield cfg(lay, "energy", a, "linear", rank=256)
            yield cfg(lay, "energy", a, "linear", rank=256, core=True)
        yield cfg("n1", "sketch", a, "tail")


def plan_router(lab):
    """Router variants at the fine granularity."""
    for lay in ("b64", "b16"):
        for a in (0.6,):
            for rank in (64, 256):
                for target in ("log", "share"):
                    for core in (False, True):
                        yield cfg(lay, "energy", a, "linear", rank=rank, target=target, core=core)
            yield cfg(lay, "energy", a, "none", rank=256, core=True)
            for rank in (64, 256):
                yield cfg(lay, "sketch", a, "tail", rank=rank)
                yield cfg(lay, "sketch", a, "none", rank=rank)
            yield cfg(lay, "sketch", a, "linear", rank=1024)


def plan_focus():
    """Granularity with an ideal router, then routers for single-neuron selection."""
    for a in (0.6, 0.78):
        for lay in ("e4", "e6", "b64", "n1"):
            yield cfg(lay, "oracle", a)
    for rank in (64, 128, 256):
        yield cfg("n1", "sketch", 0.6, "tail", rank=rank, score="plain")
        yield cfg("n1", "sketch", 0.6, "tail", rank=rank, score="bayes")
        yield cfg("n1", "sketch", 0.6, "tail", rank=rank, score="bayes", cascade=0.1)
    yield cfg("n1", "sketch", 0.6, "tail", rank=64, score="bayes", cascade=0.25)
    for a in (0.45, 0.78):
        yield cfg("n1", "sketch", a, "tail", rank=128, score="plain")
        yield cfg("n1", "sketch", a, "tail", rank=128, score="bayes", cascade=0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="focus", choices=["main", "router", "focus", "dense"])
    ap.add_argument("--adaptive", action="store_true", help="also allocate per-layer budgets (slow on CPU)")
    args = ap.parse_args()
    lab = Lab(args.model, args.cache)
    say("model and data ready")
    if args.plan == "focus":
        lab.prepare({k: SIZES[k] for k in ("e4", "e6", "b64", "n1")}, regressions=False)
    else:
        lab.prepare(SIZES)
    say("calibration ready")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = ("layout", "router", "active", "comp", "rank", "target", "core", "score", "cascade", "tag")
    ident = lambda r: json.dumps({k: r[k] for k in keys if k in r}, sort_keys=True)
    done = {ident(json.loads(line)) for line in out.read_text().splitlines()} if out.exists() else set()

    def record(res):
        with out.open("a") as f:
            f.write(json.dumps(res) + "\n")
        say({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "kl_by"})

    if not any('"dense"' in d for d in done):
        record(lab.dense(gsm=args.plan != "focus", arc=args.plan != "focus"))
    if args.plan == "dense":
        return
    plan = {"main": lambda: plan_main(lab), "router": lambda: plan_router(lab), "focus": plan_focus}[args.plan]
    for c in plan():
        if ident(c) not in done:
            record(lab.evaluate(c, arc=args.plan != "focus"))
    if args.plan == "focus" and args.adaptive:      # per-layer budgets for the best practical router
        base = cfg("n1", "sketch", 0.6, "tail", rank=128, score="bayes", cascade=0.1)
        alloc = lab.cached("alloc_focus", lambda: lab.allocate(base, [0.6, 0.45, 0.35], grid=(0.6, 0.45, 0.3, 0.15, 0.05, 0.015, 0.004)))
        for target, eps in alloc.items():
            c = dict(base, active=target, tag="adaptive")
            if ident(c) not in done:
                record(lab.evaluate(c, eps=eps))
    say("PLAN_DONE", args.plan)


if __name__ == "__main__":
    main()
