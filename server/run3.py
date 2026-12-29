"""Soft tail, higher router rank, adaptive per-token budget."""
import json, torch
from common import *
import moe

torch.manual_seed(0)
lm, head, tok = load()
data = build_data(tok)
test = data["test"]
ref = torch.load(f"{ROOT}/ref.pt")

if not os.path.exists(f"{ROOT}/outbasis.pt"):
    L = len(lm.layers)
    C = [torch.zeros(6656, 6656, device="cuda") for _ in range(L)]
    S = [torch.zeros(6656, device="cuda", dtype=torch.float64) for _ in range(L)]
    n = [0] * L

    def hook(i):
        def f(mod, args, out):
            y = out.reshape(-1, 6656).float()
            C[i].addmm_(y.T, y)
            S[i] += y.sum(0, dtype=torch.float64)
            n[i] += len(y)
        return f
    hs = [l.mlp.register_forward_hook(hook(i)) for i, l in enumerate(lm.layers)]
    for row in data["calib"][:64]:
        lm(input_ids=row[None].cuda(), use_cache=False)
    for h in hs:
        h.remove()
    basis = []
    for i in range(L):
        mu = (S[i] / n[i]).float()
        e, V = torch.linalg.eigh(C[i] / n[i] - torch.outer(mu, mu))
        basis.append(V[:, -2048:].cpu())
        C[i] = None
    torch.save(basis, f"{ROOT}/outbasis.pt")
    del C, S
    torch.cuda.empty_cache()
    print("output basis done", flush=True)
basis = torch.load(f"{ROOT}/outbasis.pt")
routers = [{k: v.cuda() for k, v in r.items()} for r in torch.load(f"{ROOT}/routers.pt")]
for r, U in zip(routers, basis):
    r["U"] = U.cuda()
results = []


def run(label, n=2, **kw):
    p = moe.Patch(lm, routers, **kw)
    with p:
        r = evaluate(lm, head, test, ref, nchunks=n)
    a = r["avg"]
    used = f" used={sum(p.log) / len(p.log):.3f}" if p.log else ""
    results.append(dict(label=label, **kw, res=r, used=used))
    print(f"{label:44s} top1={a['top1']:.4f} kl={a['kl']:.4f} ce={a['ce']:.3f}{used}", flush=True)
    json.dump(results, open(f"{ROOT}/results3.json", "w"), indent=1)


for f in [0.75, 0.5]:
    run(f"gate+sketch2048 unc0.5 {f}", mode="neurons", router="gate", frac=f, rank=2048, unc=0.5)
    run(f"sketch2048 unc0.5 {f}", mode="neurons", frac=f, rank=2048, unc=0.5)
    for t in [512, 2048]:
        run(f"gate+sketch512 unc0.5 tail{t} {f}", mode="neurons", router="gate", frac=f, unc=0.5, tail=t)
        run(f"sketch512 unc0.1 tail{t} {f}", mode="neurons", frac=f, unc=0.1, tail=t)
        run(f"sketch2048 unc0.5 tail{t} {f}", mode="neurons", frac=f, rank=2048, unc=0.5, tail=t)
for k in [3, 2, 1]:
    run(f"sketch512 core+top{k}/4 tail512", mode="experts", k=k, tail=512)
    run(f"sketch2048 core+top{k}/4 tail2048", mode="experts", k=k, rank=2048, tail=2048)
for e in [0.02, 0.05, 0.1, 0.2]:
    run(f"adaptive gate+sketch512 unc0.5 eps{e}", mode="neurons", router="gate", unc=0.5, eps=e)
    run(f"adaptive sketch2048 unc0.5 eps{e}", mode="neurons", rank=2048, unc=0.5, eps=e)
print("ALLDONE", flush=True)
