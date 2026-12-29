"""Coarse experts: per-layer and per-token number of experts."""
import json, torch
from common import *
import moe

torch.manual_seed(0)
lm, head, tok = load()
data = build_data(tok)
test = data["test"]
ref = torch.load(f"{ROOT}/ref.pt")
val = {"val": data["calib"][-3:]}
vref = reference(lm, head, val)
basis = torch.load(f"{ROOT}/outbasis.pt")
routers = [{k: v.cuda() for k, v in r.items()} for r in torch.load(f"{ROOT}/routers.pt")]
for r, U in zip(routers, basis):
    r["U"] = U.cuda()
L = len(lm.layers)
EPS = [0.6, 0.3, 0.1, 0.03, 0.005]
results = []

for rank in [1024]:
    CFG = dict(mode="experts", router="sketch", rank=rank, unc=0.3, tail=rank)
    sens = []
    for i in range(L):
        row = []
        for e in EPS:
            eps = [0.0] * L
            eps[i] = e
            p = moe.Patch(lm, routers, eps=eps, k=4, only={i}, **CFG)
            with p:
                r = evaluate(lm, head, val, vref)
            row.append((sum(p.log) / len(p.log), r["avg"]["kl"]))
        sens.append(row)
        print("layer", i, " ".join(f"{u:.2f}:{k:.5f}" for u, k in row), flush=True)
        json.dump(sens, open(f"{ROOT}/sens_k{rank}.json", "w"))

    for target in [1.0, 2.0, 2.5, 3.0]:
        lo, hi = 1e-8, 10.0
        for _ in range(60):
            lam = (lo * hi) ** 0.5
            ch = [min([(4.0, 0.0, 0.0)] + [(u, k, e) for (u, k), e in zip(row, EPS)],
                      key=lambda c: c[1] + lam * c[0]) for row in sens]
            if sum(c[0] for c in ch) / L > target:
                lo = lam
            else:
                hi = lam
        eps = [c[2] for c in ch]
        # k=4 with eps==0 falls through to plain top-4, i.e. the exact layer
        p = moe.Patch(lm, routers, eps=eps, k=4, **CFG)
        with p:
            r = evaluate(lm, head, test, ref, nchunks=4)
        n_ad = sum(1 for e in eps if e)
        used = (sum(p.log) / max(1, len(p.log)) * n_ad + 4 * (L - n_ad)) / L
        a = r["avg"]
        results.append(dict(rank=rank, target=target, eps=eps, used=used, res=r))
        print(f"rank{rank} adaptive-k target {target}: used_k={used:.2f} top1={a['top1']:.4f} kl={a['kl']:.4f} "
              f"ce={a['ce']:.3f}", flush=True)
        json.dump(results, open(f"{ROOT}/results5.json", "w"), indent=1)
print("ALLDONE", flush=True)
