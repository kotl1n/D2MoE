"""Second round: gate-first selection (exact gate for most or all neurons, sketch mainly for up).

Needs routers3.pt / outbasis3.pt from recal_raw.py. Test-set KL of every configuration goes to neurons2.jsonl,
full benchmarks (with per-layer budgets) to neurons2_full.jsonl, most informative first.
"""
import gc
import json
import time

import torch
import torch.nn.functional as F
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
CORE = 0.13
fwd = lambda row: lm(input_ids=row[None].cuda(), use_cache=False)
ref = reference(lm, head, {k: v[:2] for k, v in test.items()})
routers = torch.load(f"{ROOT}/routers3.pt")                 # P, Q, tv, m, dn (rank 1024)
bases = torch.load(f"{ROOT}/outbasis3.pt")
say("model and routers loaded")

# one calibration pass: gate/up cross-moment (for the posterior), mean |activation| (for the core)
cross = [torch.zeros(N, dtype=torch.float64, device=DEV) for _ in range(L)]
absa = [torch.zeros(N, dtype=torch.float64, device=DEV) for _ in range(L)]
count = [0] * L


def hook(i):
    def f(mod, args, out):
        x = args[0].reshape(-1, H)
        g, u = mod.gate_proj(x).float(), mod.up_proj(x).float()
        cross[i] += (g * u).sum(0, dtype=torch.float64)
        absa[i] += (F.silu(g) * u).abs().sum(0, dtype=torch.float64)
        count[i] += len(x)
    return f


handles = [m.register_forward_hook(hook(i)) for i, m in enumerate(mlps)]
for row in calib[:64]:
    fwd(row)
for h in handles:
    h.remove()
layouts = []
for i in range(L):
    routers[i]["tc"] = (cross[i] / count[i]).float().cpu()
    imp = (absa[i] / count[i]).float().cpu() * routers[i]["dn"].float().cpu()
    layouts.append(B.make_layout(dict(m=routers[i]["m"], imp=imp), 1, CORE, "cpu"))
del cross, absa
torch.cuda.empty_cache()
say("layouts built", layouts[0]["n_core"], layouts[0]["n_blocks"])


def patch(cfg, **extra):
    kw = dict(name="n1", router=cfg["router"], rank=cfg.get("rank", 1024), comp=cfg.get("comp", "tail"),
              bases=bases, tail=cfg.get("tail", 1024), score=cfg.get("score", "bayes"), cascade=cfg.get("cascade", 0.0))
    if "eps" not in extra:
        nc = layouts[0]["n_core"]
        kw["frac"] = max(0.0, min(1.0, (cfg["active"] * N - nc) / (N - nc)))
    return B.BlockPatch(mlps, layouts, routers, **kw, **extra)


def C(active, router="sketch", **extra):
    return dict(layout="n1", router=router, active=active, **extra)


def run_kl(cfg):
    p = patch(cfg)
    with p:
        r = evaluate(lm, head, test, ref, nchunks=2)["avg"]
        res = dict(cfg, kl=r["kl"], top1=r["top1"], used=sum(p.used) / len(p.used), cost=p.cost(H, N))
    gc.collect()
    torch.cuda.empty_cache()
    with open(f"{ROOT}/neurons2.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    say("KL", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
    return res


grid = [C(0.6, rank=r, cascade=c) for c in (0.4, 1.0) for r in (32, 128, 512)]
grid += [C(0.45, rank=128, cascade=1.0), C(0.45, rank=512, cascade=0.55), C(0.78, rank=128, cascade=1.0),
         C(0.6, rank=1024, cascade=0.25)]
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
    with open(f"{ROOT}/neurons2_full.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    say("RESULT", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
    gc.collect()
    torch.cuda.empty_cache()


def allocate(base_cfg, tag, targets=(0.6, 0.45, 0.35)):
    """Per-layer budgets: greedy on per-layer KL sensitivity (eps = share of expected energy left out)."""
    val = {"raw": calib[-3:]}
    vref = reference(lm, head, val)
    grid_eps = [0.6, 0.45, 0.3, 0.15, 0.05, 0.015, 0.004]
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
            say(tag, "sensitivity layer", i, [(round(u, 2), round(k, 4)) for u, k in row])
    alloc = {}
    for target in targets:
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
        say(tag, "target", target, "planned used", round(sum(c[0] for c in ch) / L, 3))
    json.dump(alloc, open(f"{ROOT}/alloc_neurons_{tag}.json", "w"))
    return alloc


KEYS = ("layout", "router", "active", "comp", "rank", "tail", "score", "cascade", "gate")


def cfg_of(r):
    return {k: r[k] for k in KEYS if k in r}


def best(pred):
    return cfg_of(min((r for r in results if r["active"] == 0.6 and r["router"] == "sketch" and pred(r)),
                      key=lambda r: r["kl"]))


practical = best(lambda r: True)
alloc = allocate(practical, "gatefirst")
for target in (0.6, 0.45, 0.35):
    run_full(dict(practical, active=target), "adaptive", eps=alloc[target])
say("FP16_DONE")

# gate weights in int8 (per row, symmetric): the gate-for-everyone pass then reads half the bytes
with torch.no_grad():
    for mm in mlps:
        W = mm.gate_proj.weight.float()
        scale = W.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
        mm.gate_proj.weight.copy_(((W / scale).round() * scale).to(mm.gate_proj.weight.dtype))
del W, scale
torch.cuda.empty_cache()
r = evaluate(lm, head, test, ref, nchunks=2)["avg"]
res = dict(layout="dense", router="-", active=1.0, gate="int8", kl=r["kl"], top1=r["top1"])
with open(f"{ROOT}/neurons2.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
say("KL", res)
results = [run_kl(C(a, rank=rk, cascade=1.0, gate="int8")) for a in (0.6, 0.45, 0.35) for rk in (32, 128)]
best8 = best(lambda r: True)
alloc = allocate(best8, "int8", targets=(0.45, 0.35))
for target in (0.45, 0.35):
    run_full(dict(best8, active=target, gate="int8"), "adaptive-int8", eps=alloc[target])
say("NEURONS_DONE")
