"""Calibrate, build routers, and measure every routing variant against the dense model."""
import json, os, sys, time, torch
from common import *
import moe

torch.manual_seed(0)
lm, head, tok = load()
data = build_data(tok)
test = data["test"]
t = time.time()
ref = reference(lm, head, test)
print("reference done", time.time() - t, flush=True)

if os.path.exists(f"{ROOT}/stats.pt"):
    stats = torch.load(f"{ROOT}/stats.pt")
else:
    stats = moe.calibrate(lm, data["calib"])
    torch.save(stats, f"{ROOT}/stats.pt")
routers = moe.build(lm, stats, rank=512)
moe.block_order(stats, routers)
torch.save([{k: v.cpu() for k, v in r.items()} for r in routers], f"{ROOT}/routers512.pt")

results = []


def run(label, **kw):
    t = time.time()
    with moe.Patch(lm, routers, **kw):
        r = evaluate(lm, head, test, ref, nchunks=4)
    results.append(dict(label=label, **kw, res=r))
    a = r["avg"]
    print(f"{label:42s} top1={a['top1']:.4f} kl={a['kl']:.4f} ce={a['ce']:.3f} (dense {a['ce_dense']:.3f}) "
          f"{time.time() - t:.0f}s", flush=True)
    json.dump(results, open(f"{ROOT}/results.json", "w"), indent=1)


run("sanity: all experts", mode="experts", k=4)
for f in [0.75, 0.5, 0.35]:
    run(f"ORACLE neurons {f:.0%}", mode="neurons", router="oracle", frac=f)
run("ORACLE neurons 50%, zero fill", mode="neurons", router="oracle", frac=0.5, fill="zero")
for k in [3, 2, 1]:
    run(f"ORACLE core+top{k}/4", mode="experts", router="oracle", k=k)
for k in [3, 2, 1]:
    run(f"sketch512 core+top{k}/4", mode="experts", k=k)
for f in [0.75, 0.5, 0.35]:
    run(f"sketch512 blocks {f:.0%}", mode="blocks", frac=f)
    run(f"sketch512 neurons {f:.0%}", mode="neurons", frac=f)
print("ALLDONE", flush=True)
