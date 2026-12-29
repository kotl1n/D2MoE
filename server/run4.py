"""Per-layer budget allocation (tuned on validation chunks, reported on test)."""
import json, torch
from common import *
import moe

torch.manual_seed(0)
lm, head, tok = load()
data = build_data(tok)
test = data["test"]
ref = torch.load(f"{ROOT}/ref.pt")
val = {"val": data["calib"][-6:]}
vref = reference(lm, head, val)
routers = [{k: v.cuda() for k, v in r.items()} for r in torch.load(f"{ROOT}/routers.pt")]
CFG = dict(mode="neurons", router="gate", rank=512, unc=0.5)
EPS = [0.4, 0.2, 0.1, 0.05, 0.02, 0.008, 0.002]
L = len(lm.layers)

if os.path.exists(f"{ROOT}/sens.json"):
    sens = json.load(open(f"{ROOT}/sens.json"))
else:
    sens = []
    for i in range(L):
        row = []
        for e in EPS:
            eps = [0.0] * L
            eps[i] = e
            p = moe.Patch(lm, routers, eps=eps, only={i}, **CFG)
            with p:
                r = evaluate(lm, head, val, vref)
            row.append((sum(p.log) / len(p.log), r["avg"]["kl"]))
        sens.append(row)
        print("layer", i, " ".join(f"{u:.2f}:{k:.5f}" for u, k in row), flush=True)
        json.dump(sens, open(f"{ROOT}/sens.json", "w"))


def allocate(target):
    lo, hi = 1e-7, 10.0
    for _ in range(60):
        lam = (lo * hi) ** 0.5
        choice = [min([(1.0, 0.0, 0.0)] + [(u, k, e) for (u, k), e in zip(row, EPS)],
                      key=lambda c: c[1] + lam * c[0]) for row in sens]
        used = sum(c[0] for c in choice) / L
        if used > target:
            lo = lam
        else:
            hi = lam
    return [c[2] for c in choice]


results = []
for target in [0.4, 0.5, 0.6, 0.65, 0.75]:
    eps = allocate(target)
    for tail in [0]:
        p = moe.Patch(lm, routers, eps=eps, **CFG)
        with p:
            r = evaluate(lm, head, test, ref, nchunks=4)
        a = r["avg"]
        used = sum(p.log) / L / (len(p.log) / max(1, sum(1 for e in eps if e)))  # mean over pruned layers
        n_pruned = sum(1 for e in eps if e)
        total = (used * n_pruned + (L - n_pruned)) / L
        results.append(dict(target=target, eps=eps, used=total, res=r))
        print(f"layer+token adaptive target {target}: used={total:.3f} top1={a['top1']:.4f} kl={a['kl']:.4f} "
              f"ce={a['ce']:.3f} (dense {a['ce_dense']:.3f})", flush=True)
        json.dump(results, open(f"{ROOT}/results4.json", "w"), indent=1)
print("ALLDONE", flush=True)
