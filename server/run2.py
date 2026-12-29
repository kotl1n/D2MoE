"""Sweep router variants (correct softcap)."""
import json, time, torch, sys
from common import *
import moe

torch.manual_seed(0)
lm, head, tok = load()
data = build_data(tok)
test = data["test"]
ref = reference(lm, head, test)
torch.save(ref, f"{ROOT}/ref.pt")
stats = torch.load(f"{ROOT}/stats.pt")
routers = moe.build(lm, stats, rank=2048)
moe.block_order(stats, routers)
torch.save([{k: v.cpu() for k, v in r.items()} for r in routers], f"{ROOT}/routers.pt")
results = []


def run(label, n=2, **kw):
    with moe.Patch(lm, routers, **kw):
        r = evaluate(lm, head, test, ref, nchunks=n)
    results.append(dict(label=label, **kw, res=r))
    a = r["avg"]
    print(f"{label:40s} top1={a['top1']:.4f} kl={a['kl']:.4f} ce={a['ce']:.3f} (dense {a['ce_dense']:.3f})", flush=True)
    json.dump(results, open(f"{ROOT}/results2.json", "w"), indent=1)


run("sanity: all experts", mode="experts", k=4)
for f in [0.75, 0.5]:
    run(f"oracle neurons {f}", mode="neurons", router="oracle", frac=f)
for k in [3, 2, 1]:
    run(f"oracle core+top{k}/4", mode="experts", router="oracle", k=k)
for f in [0.75, 0.5]:
    for rank in [256, 512, 1024, 2048]:
        run(f"sketch{rank} neurons {f}", mode="neurons", frac=f, rank=rank)
    for u in [0.1, 0.5]:
        run(f"sketch512 unc{u} neurons {f}", mode="neurons", frac=f, rank=512, unc=u)
    run(f"gate-exact+sketch512 neurons {f}", mode="neurons", router="gate", frac=f, rank=512)
    run(f"gate-exact+sketch512 unc0.5 {f}", mode="neurons", router="gate", frac=f, rank=512, unc=0.5)
for k in [3, 2]:
    run(f"sketch512 core+top{k}/4", mode="experts", k=k, rank=512)
    run(f"gate-exact core+top{k}/4", mode="experts", router="gate", k=k, rank=512)
run("oracle blocks128 0.75", mode="blocks", router="oracle", frac=0.75)
run("oracle blocks128 0.5", mode="blocks", router="oracle", frac=0.5)
print("ALLDONE", flush=True)
