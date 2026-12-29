"""The whole Muse experiment in one process, from nothing but the model: calibration, routers (global and
local), KL of router variants, per-layer budgets and benchmarks, gate-first and int8 gate.

    D2MOE_ROOT=/path/with/base/and/lora python muse_all.py          # results -> $D2MOE_ROOT/muse_all.jsonl

Needs d2moe/ on PYTHONPATH (or copied next to this file), common.py and evals.py.  Every finished number is
written at once, most informative first.  For a dry run on a small local model (CPU is enough):

    D2MOE_MODEL=/path/to/SmolLM2-360M D2MOE_TEXT=a.txt:b.txt D2MOE_ROOT=/tmp/dry python muse_all.py
"""
import gc
import json
import os
import time

import torch

from d2moe import blocks as B
from d2moe.convert import decoder, kl as kl_of, load_model, log_probs, mlps_of, token_chunks

t0 = time.time()
say = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)
torch.manual_seed(0)
DRY = os.environ.get("D2MOE_MODEL")
ROOT = os.environ.get("D2MOE_ROOT", "/marimo/moe")
OUT = os.path.join(ROOT, "muse_all.jsonl")
os.makedirs(ROOT, exist_ok=True)

# ---------------------------------------------------------------- model, data, metrics
if DRY:
    model, tok = load_model(DRY)
    files = os.environ["D2MOE_TEXT"].split(":")
    ids = token_chunks(tok, files, 28, 192)
    calib, test, held = ids[:20], {"text": ids[20:24]}, ids[24:]
    bench = None
    reference = {k: log_probs(model, v) for k, v in test.items()}

    def divergence(rows=None, ref=None):
        if rows is not None:
            return kl_of(model, rows, ref)
        return kl_of(model, test["text"], reference["text"])

    held_ref = log_probs(model, held)
    SETTINGS = dict(rank=128, local_rank=64, clusters=4, inner=256, tail=128, inputs=2000)
else:
    from common import apply_lora, build_data, evaluate as common_evaluate, reference as common_reference
    from evals import Benchmarks
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    model = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16, device_map="cpu",
                                                        attn_implementation="sdpa")
    lm, head = model.model.language_model, model.lm_head
    lm._lm_head = head
    apply_lora(lm)
    del lm._lm_head
    model.to("cuda").eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(f"{ROOT}/base")
    data = build_data(tok)
    calib, test = data["calib"], data["test"]
    held = calib[-3:]
    calib = calib[:-3]
    ref = common_reference(lm, head, {k: v[:2] for k, v in test.items()})
    held_ref = common_reference(lm, head, {"held": held})
    bench = Benchmarks(model, tok)

    def divergence(rows=None, ref_=None):
        if rows is not None:
            r = common_evaluate(lm, head, {"held": rows}, ref_)["avg"]
        else:
            r = common_evaluate(lm, head, test, ref, nchunks=2)["avg"]
        return r["kl"], r["top1"]

    SETTINGS = dict(rank=1024, local_rank=512, clusters=8, inner=1024, tail=1024, inputs=16000)

base, mlps = decoder(model), mlps_of(model)
L = len(mlps)
N, H = mlps[0].gate_proj.weight.shape
DEV = mlps[0].down_proj.weight.device
CORE = 0.13
say(f"model ready: {L} layers, hidden {H}, FFN {N}")


def record(res):
    with open(OUT, "a") as f:
        f.write(json.dumps(res) + "\n")
    say({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})


# ---------------------------------------------------------------- calibration
stats = B.collect_stats(lambda row: base(input_ids=row[None].to(DEV), use_cache=False), mlps, calib,
                        inputs=SETTINGS["inputs"])
say("statistics collected")
routers, mixtures, bases, layouts = [], [], [], []
for i, (m, s) in enumerate(zip(mlps, stats)):
    r = B.fit_sketch_router(m, s, min(SETTINGS["rank"], H))
    mixtures.append(B.fit_mixture_router(m, s["x"], r, k=SETTINGS["clusters"], rank=min(SETTINGS["local_rank"], H),
                                         inner=min(SETTINGS["inner"], H)))
    routers.append(r)
    bases.append(B.output_basis(s, DEV, SETTINGS["tail"]))
    layouts.append(B.make_layout(s, 1, CORE, "cpu"))
    stats[i] = None
    if i % 13 == 0:
        say("routers fitted for layer", i)
del stats
gc.collect()
torch.cuda.is_available() and torch.cuda.empty_cache()
say("calibration done")
n_core, n_rest = layouts[0]["n_core"], layouts[0]["n_blocks"]


flat = [dict(perm=torch.arange(N), n_core=0, n_blocks=N, block=1)] * L      # up-first needs no always-on core


def patch(cfg, eps=None, only=None):
    router = cfg["router"]
    core = 0 if router == "upfirst" else n_core
    frac = max(0.0, min(1.0, (cfg["active"] * N - core) / (N - core)))
    return B.BlockPatch(mlps, flat if router == "upfirst" else layouts,
                        mixtures if router == "mixture" or cfg.get("local") else routers, bases=bases, name="n1",
                        router=router, rank=cfg["rank"], comp="tail", tail=SETTINGS["tail"], frac=frac, eps=eps,
                        cascade=cfg["cascade"], beta=cfg.get("beta", 1.0), only=only)


def run_kl(cfg, **extra):
    p = patch(cfg)
    with p:
        k, top1 = divergence()
        res = dict(cfg, kl=k, top1=top1, used=sum(p.used) / len(p.used), **extra)
        res["cost"] = p.cost(H, N, res["used"])
    record(res)
    gc.collect()
    torch.cuda.is_available() and torch.cuda.empty_cache()
    return res


R, LR = min(SETTINGS["rank"], H), min(SETTINGS["local_rank"], H)


def C(active, router, rank, cascade, **extra):
    return dict(router=router, active=active, rank=rank, cascade=cascade, **extra)


# up-first (exact up everywhere, gate from a sketch) first: by far the best on small models
grid = [C(0.65, "upfirst", LR // 8, 0.1), C(0.5, "upfirst", LR // 8, 0.1), C(0.35, "upfirst", LR // 8, 0.1),
        C(0.5, "upfirst", LR // 8, 0.0), C(0.5, "upfirst", LR // 2, 0.1), C(0.5, "upfirst", LR // 32, 0.1),
        C(0.5, "upfirst", LR // 8, 0.25), C(0.5, "upfirst", LR // 8, 0.1, local=True),
        C(0.6, "mixture", LR // 2, 0.1), C(0.6, "sketch", R, 0.1), C(0.6, "sketch", R // 4, 0.25),
        C(0.6, "mixture", LR, 0.1), C(0.6, "mixture", LR // 2, 0.25), C(0.6, "mixture", LR // 4, 0.25),
        C(0.45, "sketch", R, 0.1), C(0.45, "mixture", LR // 2, 0.1), C(0.45, "mixture", LR, 0.1),
        C(0.6, "mixture", LR // 2, 0.1, beta=0.25), C(0.6, "sketch", R, 0.1, beta=0.25),
        C(0.6, "sketch", R // 8, 1.0), C(0.6, "mixture", LR // 4, 1.0), C(0.45, "mixture", LR // 4, 1.0)]
results = [run_kl(c) for c in grid]
say("GRID_DONE")


def allocate(cfg, targets=(0.65, 0.5, 0.4)):
    """Per-layer budgets: greedy on per-layer KL sensitivity (eps = share of expected energy left out)."""
    grid_eps = [0.6, 0.45, 0.3, 0.15, 0.05, 0.015, 0.004]
    sens = []
    for i in range(L):
        row = []
        for e in grid_eps:
            p = patch(cfg, eps=[e if j == i else 0.0 for j in range(L)], only={i})
            with p:
                k, _ = divergence(held, held_ref)
            row.append((sum(p.used) / len(p.used), k))
        sens.append(row)
        if i % 13 == 0:
            say("sensitivity layer", i, [(round(u, 2), round(k, 4)) for u, k in row])
    out = {}
    for target in targets:
        lo, hi = 1e-9, 1e3
        for _ in range(70):
            lam = (lo * hi) ** 0.5
            chosen = [min([(1.0, 0.0, 0.0)] + [(u, k, e) for (u, k), e in zip(row, grid_eps)],
                          key=lambda c: c[1] + lam * c[0]) for row in sens]
            if sum(c[0] for c in chosen) / L > target:
                lo = lam
            else:
                hi = lam
        out[target] = [c[2] for c in chosen]
        say("target", target, "planned share", round(sum(c[0] for c in chosen) / L, 3))
    return out


def full(cfg, eps, tag):
    p = patch(cfg, eps=eps)
    with p:
        k, top1 = divergence()
        res = dict(cfg, tag=tag, kl=k, top1=top1)
        if bench:
            res["arc"], res["mmlu"], res["gsm8k"] = bench.run_arc(), bench.run_mmlu(), bench.run_gsm()
        res["used"] = sum(p.used) / len(p.used)
        res["cost"] = p.cost(H, N, res["used"])
    record(res)
    gc.collect()
    torch.cuda.is_available() and torch.cuda.empty_cache()


def best(pred):
    pool = [r for r in results if r["active"] == 0.6 and r["router"] != "upfirst" and r["cascade"] < 1 and pred(r)]
    top = min(pool, key=lambda r: r["kl"])
    return {k: top[k] for k in ("router", "active", "rank", "cascade", "beta") if k in top}


if bench:
    record(dict(tag="dense", arc=bench.run_arc(), mmlu=bench.run_mmlu(), gsm8k=bench.run_gsm()))
upfirst = dict(router="upfirst", active=0.5, rank=LR // 8, cascade=0.1)
for tag, cfg in (("upfirst", upfirst), ("local", best(lambda r: r["router"] == "mixture")),
                 ("global", best(lambda r: r["router"] == "sketch"))):
    alloc = allocate(cfg)
    json.dump(alloc, open(os.path.join(ROOT, f"alloc_{tag}.json"), "w"))
    for target, eps in alloc.items():
        full(dict(cfg, active=target), eps, f"adaptive-{tag}")
say("FP16_DONE")

# the gate in int8 (per row, symmetric): gate-first then reads half the bytes of the gate
with torch.no_grad():
    for m in mlps:
        W = m.gate_proj.weight.float()
        scale = W.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
        m.gate_proj.weight.copy_(((W / scale).round() * scale).to(m.gate_proj.weight.dtype))
k, top1 = divergence()
record(dict(router="-", active=1.0, gate="int8", kl=k, top1=top1))
results = [run_kl(C(a, "mixture", LR // 4, 1.0), gate="int8") for a in (0.6, 0.45, 0.35)]
with torch.no_grad():                        # and up in int8: what up-first reads for every neuron
    for m in mlps:
        W = m.up_proj.weight.float()
        scale = W.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
        m.up_proj.weight.copy_(((W / scale).round() * scale).to(m.up_proj.weight.dtype))
k, top1 = divergence()
record(dict(router="-", active=1.0, gate="int8", up="int8", kl=k, top1=top1))
alloc = json.load(open(os.path.join(ROOT, "alloc_upfirst.json")))
for target, eps in alloc.items():
    full(dict(upfirst, active=float(target)), eps, "upfirst-int8")
say("ALL_DONE")
