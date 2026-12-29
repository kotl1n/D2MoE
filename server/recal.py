"""Rebuild router, expert grouping and per-layer budgets on chat + raw text."""
import json, random, torch
from common import *
import moe

torch.manual_seed(0)
lm, head, tok = load()
data = build_data(tok)
seqs = torch.load(f"{ROOT}/chat_seqs.pt")
random.Random(2).shuffle(seqs)


def pack(items, n=2048):
    """Concatenate conversations into fixed-size chunks (the tail that does not fill one is dropped)."""
    flat = torch.cat(items)
    return flat[: len(flat) // n * n].view(-1, n)


val_chat = pack(seqs[::16])[:2]
cal_chat = pack([s for i, s in enumerate(seqs) if i % 16])
calib = torch.cat([cal_chat, data["calib"][:64]])
calib = calib[torch.randperm(len(calib))]
print("calibration chunks: chat", len(cal_chat), "raw", 64, "validation chat", len(val_chat), flush=True)

stats = moe.calibrate(lm, calib)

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
for row in calib[::2]:
    lm(input_ids=row[None].cuda(), use_cache=False)
for h in hs:
    h.remove()
basis = []
for i in range(L):
    mu = (S[i] / n[i]).float()
    e, V = torch.linalg.eigh(C[i] / n[i] - torch.outer(mu, mu))
    basis.append(V[:, -1024:].cpu())
    C[i] = None
torch.save(basis, f"{ROOT}/outbasis2.pt")
del C, S
torch.cuda.empty_cache()
print("output basis done", flush=True)

routers = moe.build(lm, stats, rank=1024)
torch.save([{k: v.cpu() for k, v in r.items()} for r in routers], f"{ROOT}/routers2.pt")
for r, U in zip(routers, basis):
    r["U"] = U.cuda()
del stats

val = {"chat": val_chat, "raw": data["calib"][-1:]}
vref = reference(lm, head, val)


def tune(name, grid, full, patch_kw, targets):
    """Per-layer sensitivity, then Lagrangian allocation of the average budget."""
    sens = []
    for i in range(L):
        row = []
        for e in grid:
            eps = [0.0] * L
            eps[i] = e
            p = moe.Patch(lm, routers, eps=eps, only={i}, **patch_kw)
            with p:
                r = evaluate(lm, head, val, vref)
            row.append((sum(p.log) / len(p.log), r["avg"]["kl"]))
        sens.append(row)
        print(name, "layer", i, " ".join(f"{u:.2f}:{k:.5f}" for u, k in row), flush=True)
    json.dump(sens, open(f"{ROOT}/sens2_{name}.json", "w"))
    out = []
    for target in targets:
        lo, hi = 1e-8, 10.0
        for _ in range(60):
            lam = (lo * hi) ** 0.5
            ch = [min([(full, 0.0, 0.0)] + [(u, k, e) for (u, k), e in zip(row, grid)],
                      key=lambda c: c[1] + lam * c[0]) for row in sens]
            if sum(c[0] for c in ch) / L > target:
                lo = lam
            else:
                hi = lam
        eps = [c[2] for c in ch]
        out.append(dict(target=target, eps=eps, predicted=sum(c[0] for c in ch) / L))
        print(name, "target", target, "predicted budget", round(out[-1]["predicted"], 3), flush=True)
    json.dump(out, open(f"{ROOT}/alloc2_{name}.json", "w"))


tune("experts", [0.6, 0.3, 0.1, 0.03, 0.005], 4.0,
     dict(mode="experts", router="sketch", rank=1024, unc=0.3, tail=1024, k=4), [2.0, 2.5, 3.0])
tune("neurons", [0.2, 0.1, 0.05, 0.02, 0.005], 1.0,
     dict(mode="neurons", router="gate", rank=1024, unc=0.5), [0.5, 0.6])
if not os.path.exists(f"{ROOT}/ref.pt"):     # dense outputs on the test text, used by bench2.py
    torch.save(reference(lm, head, data["test"]), f"{ROOT}/ref.pt")
print("RECAL_DONE", flush=True)
