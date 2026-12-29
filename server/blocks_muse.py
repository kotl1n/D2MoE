"""Many small experts (blocks) + cheap routers on Muse. Needs routers3.pt / outbasis3.pt from recal_raw.py.

Results are appended to blocks.jsonl after every configuration (most informative first).
"""
import gc
import json
import time

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from common import *
from d2moe import blocks as B
from evals import Benchmarks

t0 = time.time()
say = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)
torch.manual_seed(0)
model = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16, device_map="cpu",
                                                    attn_implementation="sdpa")
lm, head = model.model.language_model, model.lm_head
lm._lm_head = head
apply_lora(lm)
del lm._lm_head
model.to(DEV).eval().requires_grad_(False)
tok = AutoTokenizer.from_pretrained(f"{ROOT}/base")
data = build_data(tok)
calib, test = data["calib"], data["test"]
L = len(lm.layers)
mlps = [l.mlp for l in lm.layers]
H, N = 6656, 19968
fwd = lambda row: lm(input_ids=row[None].cuda(), use_cache=False)
ref = reference(lm, head, {k: v[:2] for k, v in test.items()})
routers = torch.load(f"{ROOT}/routers3.pt")                 # P, Q, tv, m, dn (rank 1024)
bases = torch.load(f"{ROOT}/outbasis3.pt")
say("model and routers loaded")

stats = B.collect_stats(fwd, mlps, calib[:64], covariances=False)
say("profiles collected")
CORE = 0.13
SIZES = (832, 256, 64)
layouts = {f"b{s}": [B.make_layout(st, s, CORE, DEV) for st in stats] for s in SIZES}
layouts["n1"] = [B.make_layout(st, 1, CORE, DEV) for st in stats]
for st in stats:
    st.pop("prof")
torch.save(layouts, f"{ROOT}/layouts.pt")
say("layouts built", {k: (v[0]["n_core"], v[0]["n_blocks"]) for k, v in layouts.items()})
fits = B.fit_regressions(fwd, mlps, calib[64:112], {k: layouts[k] for k in ("b832", "b256", "b64")}, routers, bases,
                         energy_ranks=(256, 512), comp_rank=256, comp_out=128)
torch.save(fits, f"{ROOT}/fits_blocks.pt")
say("regressions fitted")
gc.collect()
torch.cuda.empty_cache()


def frac_for(lay, active):
    return max(0.0, min(1.0, (active * N - lay["n_core"]) / (lay["n_blocks"] * lay["block"])))


def patch(cfg, **extra):
    lay = layouts[cfg["layout"]]
    kw = dict(name=cfg["layout"], router=cfg["router"], rank=cfg.get("rank", 1024), comp=cfg.get("comp", "none"),
              bases=bases, fits=fits, comp_rank=256, comp_out=128, tail=cfg.get("tail", 1024),
              target=cfg.get("target", "log"))
    if "eps" not in extra:
        kw["frac"] = frac_for(lay[0], cfg["active"])
    return B.BlockPatch(mlps, lay, routers, **kw, **extra)


def run_kl(cfg):
    p = patch(cfg)
    with p:
        r = evaluate(lm, head, test, ref, nchunks=2)["avg"]
        res = dict(cfg, kl=r["kl"], top1=r["top1"], used=sum(p.used) / len(p.used), cost=p.cost(H, N))
    gc.collect()
    torch.cuda.empty_cache()
    with open(f"{ROOT}/blocks.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    say("KL", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
    return res


def C(layout, router, active, comp="none", rank=1024, **extra):
    return dict(layout=layout, router=router, active=active, comp=comp, rank=rank, **extra)


grid = []
for a in (0.6, 0.78):
    grid += [C(f"b{s}", "oracle", a) for s in SIZES] + [C("n1", "oracle", a)]
    grid += [C(f"b{s}", "sketch", a, "tail") for s in SIZES] + [C("n1", "sketch", a, "tail")]
    grid += [C(f"b{s}", "energy", a, "linear", 512) for s in SIZES]
    grid += [C(f"b{s}", "energy", a, "linear", 512, target="share") for s in SIZES]
grid += [C("b256", "sketch", 0.6, "none"), C("b256", "sketch", 0.6, "tail", tail=256), C("b256", "sketch", 0.6, "tail", 256),
         C("b256", "sketch", 0.6, "linear", 256), C("b256", "oracle", 0.6, "linear"),
         C("b256", "energy", 0.6, "none", 512), C("b256", "energy", 0.6, "linear", 256),
         C("b256", "energy", 0.6, "linear", 256, target="share"), C("b64", "energy", 0.6, "linear", 256, target="share")]
results = [run_kl(c) for c in grid]
say("GRID_DONE")

bench = Benchmarks(model, tok)


def run_full(cfg, tag, **extra):
    p = patch(cfg, **extra)
    with p:
        r = evaluate(lm, head, test, ref, nchunks=2)["avg"]
        res = dict(cfg, tag=tag, kl=r["kl"], top1=r["top1"])
        res["arc"] = bench.run_arc()
        res["mmlu"] = bench.run_mmlu()
        res["gsm8k"] = bench.run_gsm()
        res["used"] = sum(p.used) / len(p.used)
        res["cost"] = p.cost(H, N, res["used"])
    with open(f"{ROOT}/blocks_full.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    say("RESULT", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
    gc.collect()
    torch.cuda.empty_cache()


def best(active, routers_ok=("sketch", "energy")):
    pool = [r for r in results if r["active"] == active and r["router"] in routers_ok and r["layout"] != "n1"]
    return min(pool, key=lambda r: r["kl"])


KEYS = ("layout", "router", "active", "comp", "rank", "target", "tail")


def cfg_of(r):
    return {k: r[k] for k in KEYS if k in r}


def allocate(base_cfg, tag):
    """Per-layer budgets for one configuration: greedy on per-layer KL sensitivity (as in recal_raw.py)."""
    val = {"raw": calib[-3:]}
    vref = reference(lm, head, val)
    grid_eps = [0.3, 0.1, 0.03, 0.01, 0.002]
    sens = []
    for i in range(L):
        row = []
        for e in grid_eps:
            p = patch(base_cfg, eps=[e if j == i else 0.0 for j in range(L)], only={i})
            with p:
                r = evaluate(lm, head, val, vref)
            row.append((sum(p.used) / len(p.used), r["avg"]["kl"]))
        sens.append(row)
        if i % 13 == 0:
            say(tag, "sensitivity layer", i)
    alloc = {}
    for target in (0.6, 0.78, 0.45):
        lo, hi = 1e-8, 100.0
        for _ in range(60):
            lam = (lo * hi) ** 0.5
            ch = [min([(1.0, 0.0, 0.0)] + [(u, k, e) for (u, k), e in zip(row, grid_eps)],
                      key=lambda c: c[1] + lam * c[0]) for row in sens]
            if sum(c[0] for c in ch) / L > target:
                lo = lam
            else:
                hi = lam
        alloc[target] = [c[2] for c in ch]
    json.dump(alloc, open(f"{ROOT}/alloc_blocks_{tag}.json", "w"))
    return alloc


practical = cfg_of(best(0.6))
alloc = allocate(practical, "best")
for target in (0.6, 0.78, 0.45):
    run_full(dict(practical, active=target), "adaptive", eps=alloc[target])
for a in (0.6, 0.78):
    run_full(cfg_of(best(a)), "uniform")
    cheap = best(a, ("energy",))
    if cheap["router"] != best(a)["router"]:
        run_full(cfg_of(cheap), "uniform-cheap")
cheap = cfg_of(best(0.6, ("energy",)))
if cheap["router"] != practical["router"]:
    alloc = allocate(cheap, "cheap")
    for target in (0.6, 0.78):
        run_full(dict(cheap, active=target), "adaptive-cheap", eps=alloc[target])
say("BLOCKS_DONE")
