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
    lm.to("cuda")
    head.to("cuda")
    # Drop unused vision submodules in text-only runs so model.device is cuda:0 (needed by .generate())
    for _name in ("visual", "vision_tower", "vision_model", "vision_adapter", "vision_projection",
                  "multi_modal_projector", "mm_projector", "perception_emb_norm"):
        if getattr(model.model, _name, None) is not None:
            setattr(model.model, _name, None)
    model.eval().requires_grad_(False)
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
say(f"model ready: {L} layers, hidden {H}, FFN {N}, VRAM alloc {torch.cuda.memory_allocated() / 1e9:.2f} GB"
    if torch.cuda.is_available() else f"model ready: {L} layers, hidden {H}, FFN {N}")


def record(res):
    with open(OUT, "a") as f:
        f.write(json.dumps(res) + "\n")
    say({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})


def load_existing():
    rows = []
    if os.path.exists(OUT):
        for line in open(OUT):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def cfg_key(c):
    return (c.get("tag"), c.get("router"), c.get("active"), c.get("rank"), c.get("cascade"),
            c.get("fill"), c.get("beta"), bool(c.get("local", False)), c.get("weights"))


def export_upfirst_artifact(routers, bases, layouts, up_rank, budgets=None, path=None):
    """Save a compact standalone artifact compatible with `python -m d2moe.run`."""
    path = path or os.path.join(ROOT, "muse-glimmer-1.5-30b-upfirst.d2moe.pt")
    r_trunc = []
    for r in routers:
        keep = min(up_rank, r["P"].shape[0])
        r_trunc.append(dict(
            P=r["P"][-keep:].clone().cpu(),
            Q=r["Q"][:, -keep:].clone().cpu(),
            tv=r["tv"].clone().cpu(),
            tc=r["tc"].clone().cpu(),
            m=r["m"].clone().cpu(),
            dn=r["dn"].clone().cpu(),
        ))
    b_trunc = [b[:, -min(256, b.shape[1]):].clone().cpu() for b in bases]
    bmap = {}
    if budgets:
        for k, v in budgets.items():
            bmap[f"{float(k):g}"] = v
    art = dict(routers=r_trunc, bases=b_trunc, layouts=layouts, rank=up_rank, tail=b_trunc[0].shape[1], budgets=bmap)
    tmp = path + ".tmp"
    torch.save(art, tmp)
    os.replace(tmp, path)
    say(f"exported standalone artifact: {path} ({os.path.getsize(path) / 1e9:.2f} GB)")


# ---------------------------------------------------------------- calibration (cached)
cache_paths = {
    "routers": os.path.join(ROOT, "routers_all.pt"),
    "mixtures": os.path.join(ROOT, "mixtures_all.pt"),
    "bases": os.path.join(ROOT, "bases_all.pt"),
    "layouts": os.path.join(ROOT, "layouts_all.pt"),
}
if all(os.path.exists(p) for p in cache_paths.values()):
    say("loading cached calibration artifacts from", ROOT)
    routers = torch.load(cache_paths["routers"], map_location="cpu", weights_only=False)
    mixtures = torch.load(cache_paths["mixtures"], map_location="cpu", weights_only=False)
    bases = torch.load(cache_paths["bases"], map_location="cpu", weights_only=False)
    layouts = torch.load(cache_paths["layouts"], map_location="cpu", weights_only=False)
else:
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
    if not DRY:
        for k, obj in (("routers", routers), ("mixtures", mixtures), ("bases", bases), ("layouts", layouts)):
            tmp = cache_paths[k] + ".tmp"
            torch.save(obj, tmp)
            os.replace(tmp, cache_paths[k])
        say("saved calibration cache to", ROOT)
say("calibration done")
n_core, n_rest = layouts[0]["n_core"], layouts[0]["n_blocks"]


flat = [dict(perm=torch.arange(N), n_core=0, n_blocks=N, block=1)] * L      # up-first needs no always-on core


def patch(cfg, eps=None, only=None):
    router = cfg["router"]
    up = router == "upfirst"
    fill = cfg.get("fill", "int2" if up else "tail")                    # how skipped neurons are accounted for
    beta = cfg.get("beta", 0.1 if up and fill.startswith("int") else 1.0)
    core = 0 if up else n_core
    frac = max(0.0, min(1.0, (cfg["active"] * N - core) / (N - core)))
    return B.BlockPatch(mlps, flat if up else layouts,
                        mixtures if router == "mixture" or cfg.get("local") else routers, bases=bases, name="n1",
                        router=router, rank=cfg["rank"], comp=fill, tail=SETTINGS["tail"], frac=frac, eps=eps,
                        cascade=cfg["cascade"], beta=beta, only=only)


def run_kl(cfg, down_bits=16, **extra):
    p = patch(cfg)
    with p:
        k, top1 = divergence()
        used = sum(p.used) / len(p.used)
        res = dict(cfg, kl=k, top1=top1, used=used, **extra)
        res["cost"] = p.cost(H, N, used)
        if cfg["router"] == "upfirst":
            res["traffic"] = p.traffic(used, down_bits=down_bits)
    if torch.cuda.is_available():
        res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    record(res)
    gc.collect()
    torch.cuda.is_available() and torch.cuda.empty_cache()
    return res


R, LR = min(SETTINGS["rank"], H), min(SETTINGS["local_rank"], H)


def C(active, router, rank, cascade, **extra):
    return dict(router=router, active=active, rank=rank, cascade=cascade, **extra)


# up-first (exact up everywhere, gate from a sketch, skipped neurons through a 2-bit down) first: by far the
# best on small models
UP = LR // 8
if not DRY:
    export_upfirst_artifact(routers, bases, layouts, up_rank=UP)

existing = load_existing()
done_map = {cfg_key(r): r for r in existing}

grid = [C(0.5, "upfirst", UP, 0.25), C(0.35, "upfirst", UP, 0.25), C(0.65, "upfirst", UP, 0.25),
        C(0.5, "upfirst", UP, 0.1), C(0.35, "upfirst", UP, 0.5), C(0.25, "upfirst", UP, 0.5),
        C(0.5, "upfirst", UP, 0.25, local=True), C(0.35, "upfirst", UP, 0.25, local=True),
        C(0.5, "upfirst", UP, 0.25, fill="tail", beta=1.0), C(0.5, "upfirst", UP, 0.25, fill="int4"),
        C(0.5, "upfirst", LR // 2, 0.25), C(0.5, "upfirst", LR // 32, 0.25), C(0.5, "upfirst", UP, 0.25, beta=0.3),
        C(0.6, "mixture", LR // 2, 0.1), C(0.6, "sketch", R, 0.1), C(0.6, "sketch", R // 4, 0.25),
        C(0.6, "mixture", LR, 0.1), C(0.6, "mixture", LR // 2, 0.25), C(0.6, "mixture", LR // 4, 0.25),
        C(0.45, "sketch", R, 0.1), C(0.45, "mixture", LR // 2, 0.1), C(0.45, "mixture", LR, 0.1),
        C(0.6, "mixture", LR // 2, 0.1, beta=0.25), C(0.6, "sketch", R, 0.1, beta=0.25),
        C(0.6, "sketch", R // 8, 1.0), C(0.6, "mixture", LR // 4, 1.0), C(0.45, "mixture", LR // 4, 1.0)]
results = []
for c in grid:
    k = cfg_key(c)
    if k in done_map:
        say("skip cached grid:", c)
        results.append(done_map[k])
    else:
        r = run_kl(c)
        done_map[k] = r
        results.append(r)
say("GRID_DONE")


def allocate(cfg, targets=(0.65, 0.5, 0.35)):
    """Per-layer budgets: greedy on per-layer KL sensitivity (eps = share of expected energy left out)."""
    grid_eps = [0.8, 0.6, 0.45, 0.3, 0.15, 0.05, 0.015, 0.004]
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
        out[str(target)] = [c[2] for c in chosen]
        say("target", target, "planned share", round(sum(c[0] for c in chosen) / L, 3))
    return out


def full(cfg, eps, tag, down_bits=16):
    k = cfg_key(dict(cfg, tag=tag))
    if k in done_map:
        say("skip cached full:", tag, cfg)
        return
    p = patch(cfg, eps=eps)
    with p:
        kv, top1 = divergence()
        res = dict(cfg, tag=tag, kl=kv, top1=top1)
        if bench:
            res["arc"], res["mmlu"], res["gsm8k"] = bench.run_arc(), bench.run_mmlu(), bench.run_gsm(batch=10)
        res["used"] = sum(p.used) / len(p.used)
        res["cost"] = p.cost(H, N, res["used"])
        if cfg["router"] == "upfirst":
            res["traffic"] = p.traffic(res["used"], down_bits=down_bits)
    if torch.cuda.is_available():
        res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    record(res)
    done_map[k] = res
    gc.collect()
    torch.cuda.is_available() and torch.cuda.empty_cache()


def best(pred):
    pool = [r for r in results if r["active"] == 0.6 and r["router"] != "upfirst" and r["cascade"] < 1 and pred(r)]
    top = min(pool, key=lambda r: r["kl"])
    return {k: top[k] for k in ("router", "active", "rank", "cascade", "beta") if k in top}


if bench and not any(r.get("tag") == "dense" for r in existing):
    record(dict(tag="dense", arc=bench.run_arc(), mmlu=bench.run_mmlu(), gsm8k=bench.run_gsm(batch=10)))
upfirst = dict(router="upfirst", active=0.5, rank=UP, cascade=0.25)
for tag, cfg, targets in (
    ("upfirst", upfirst, (0.65, 0.5, 0.35, 0.25)),
    ("local", best(lambda r: r["router"] == "mixture"), (0.65, 0.5, 0.35)),
    ("global", best(lambda r: r["router"] == "sketch"), (0.65, 0.5, 0.35)),
):
    alloc_path = os.path.join(ROOT, f"alloc_{tag}.json")
    if os.path.exists(alloc_path):
        alloc = json.load(open(alloc_path))
        say("loaded cached alloc:", alloc_path)
    else:
        alloc = allocate(cfg, targets=targets)
        json.dump(alloc, open(alloc_path, "w"))
    if tag == "upfirst" and not DRY:
        export_upfirst_artifact(routers, bases, layouts, up_rank=UP, budgets=alloc)
    for target, eps in alloc.items():
        full(dict(cfg, active=float(target)), eps, f"adaptive-{tag}", down_bits=16)
say("FP16_DONE")

# every FFN weight in int8 (rows of gate and up, columns of down): the honest baseline for byte counts
def int8_(W, dim):
    scale = W.abs().amax(dim, keepdim=True).clamp_min(1e-12) / 127
    return (W / scale).round() * scale


with torch.no_grad():
    for m in mlps:
        for w, dim in ((m.gate_proj.weight, 1), (m.up_proj.weight, 1), (m.down_proj.weight, 0)):
            w.copy_(int8_(w.float(), dim).to(w.dtype))
int8_base_cfg = dict(router="-", active=1.0, weights="int8")
if cfg_key(int8_base_cfg) not in done_map:
    k, top1 = divergence()
    record(dict(int8_base_cfg, kl=k, top1=top1))
alloc = json.load(open(os.path.join(ROOT, "alloc_upfirst.json")))
for target, eps in alloc.items():
    full(dict(upfirst, active=float(target)), eps, "upfirst-int8", down_bits=8)
say("ALL_DONE")
