"""Offline: the mixture-of-subspaces router measured on the FFN output error (Bayes score, posterior fill,
optional exact-gate cascade), against the single global basis.

    python -I mixture_cascade_lab.py /home/user/cache/qwen3/inputs.pt
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade_lab import bayes, evaluate, select  # noqa: E402
from mixture_lab import kmeans  # noqa: E402
from router_lab import Layer  # noqa: E402

torch.set_num_threads(2)


def local_router(x, W, w, rank, shrink, C_all, N):
    """Sketch of one cluster: y ~= Q P (x - mu) + W mu, with the residual (co)variances inside the cluster."""
    mu = x.mean(0)
    d = x - mu
    C = (d.T @ d + shrink * C_all) / (len(x) + shrink)
    C += torch.eye(len(C)) * (C.diagonal().mean() * 1e-4)
    e, V = torch.linalg.eigh(C)
    e = e.clamp_min(e.max() * 1e-7)
    half, ihalf = (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T
    B = (W * w[:, None]) @ half
    _, Ev = torch.linalg.eigh(B.T @ B)
    Vr = Ev[:, -rank:]
    P, Q = Vr.T @ ihalf, W @ (half @ Vr)
    root = W @ half
    tv, tc = root.pow(2).sum(1), (root[:N] * root[N:]).sum(1)
    rv = (tv - Q.pow(2).sum(1)).clamp_min(1e-12)
    cgu = tc - (Q[:N] * Q[N:]).sum(1)
    return dict(mu=mu, P=P, Q=Q, offset=mu @ W.T, vg=rv[:N], vu=rv[N:], cgu=cgu)


def main(path):
    blob = torch.load(path)
    layers = sorted(blob["x"]["fit"])
    table = {}
    for i in layers:
        L = Layer(blob["x"]["fit"][i], blob["x"]["test"][i], blob["w"][i])
        D, N = blob["w"][i]["down_proj"], L.N
        x = L.x_test
        W = torch.cat([L.G, L.U])
        w = L.dn.sqrt().repeat(2)
        g_true, u_true = x @ L.G.T, x @ L.U.T
        a = F.silu(g_true) * u_true
        mean_all = L.x_fit.mean(0)
        dc = L.x_fit - mean_all
        C_all = dc.T @ dc / len(L.x_fit)
        _, V = torch.linalg.eigh(C_all)
        lead = V[:, -32:]
        norm = lambda y: F.normalize((y - mean_all) @ lead, dim=1)
        for frac in (0.4, 0.6, 0.8):
            table.setdefault((frac, "oracle"), []).append(
                (evaluate(L, D, a, select(L, L.E_test, frac), L.m.expand_as(a)), 0.0))
        for k in (1, 4, 16):
            if k > 1:
                cent = kmeans(norm(L.x_fit), k)
                lab_fit, lab_test = (torch.cdist(norm(y), cent).argmin(1) for y in (L.x_fit, x))
            else:
                lab_fit, lab_test = torch.zeros(len(L.x_fit), dtype=int), torch.zeros(len(x), dtype=int)
            for rank in (64, 128, 256):
                g, u = torch.empty_like(g_true), torch.empty_like(u_true)
                vg, vu, cgu = (torch.empty_like(g_true) for _ in range(3))
                for j in range(k):
                    mine, t = lab_fit == j, lab_test == j
                    if not t.any():
                        continue
                    r = local_router(L.x_fit[mine], W, w, rank, 256.0, C_all, N)
                    y = (x[t] - r["mu"]) @ r["P"].T @ r["Q"].T + r["offset"]
                    g[t], u[t] = y[:, :N], y[:, N:]
                    vg[t], vu[t], cgu[t] = r["vg"], r["vu"], r["cgu"]
                mean = torch.empty_like(g_true)
                energy = torch.empty_like(g_true)
                for s in range(0, len(x), 512):
                    sl = slice(s, s + 512)
                    mean[sl], energy[sl] = bayes(L, g[sl], u[sl], vg[sl], vu[sl], cgu[sl], 3)
                cost = (rank * (L.H + 2 * N) + 32 * L.H * (k > 1)) / (3 * N * L.H)
                for frac in (0.4, 0.6, 0.8):
                    table.setdefault((frac, f"k={k:<2} r{rank}"), []).append(
                        (evaluate(L, D, a, select(L, energy, frac), mean), cost))
                    for extra in (0.1, 0.25):
                        cand = select(L, energy, min(1.0, frac + extra))
                        slope = cgu / vg.clamp_min(1e-12)
                        cond = (vu - cgu * slope).clamp_min(0)
                        gc = g_true.gather(1, cand)
                        uc = u.gather(1, cand) + slope.gather(1, cand) * (gc - g.gather(1, cand))
                        mc = F.silu(gc) * uc
                        ec = (F.silu(gc) ** 2 * (uc ** 2 + cond.gather(1, cand)) - 2 * L.m[cand] * mc
                              + L.m[cand] ** 2) * L.dn[cand] ** 2
                        score = torch.full_like(energy, -1.0).scatter_(1, cand, ec)
                        fill = mean.clone().scatter_(1, cand, mc)
                        table.setdefault((frac, f"k={k:<2} r{rank} cascade +{extra:.0%}"), []).append(
                            (evaluate(L, D, a, select(L, score, frac), fill), cost + extra / 3))
        print("layer", i, "done", flush=True)

    for frac in (0.4, 0.6, 0.8):
        print(f"\n== active {frac:.0%}: FFN output error / output variance (mean over layers) ==")
        rows = sorted((sum(e for e, c in v) / len(v), sum(c for e, c in v) / len(v), n)
                      for (f, n), v in table.items() if f == frac)
        for e, c, n in rows:
            print(f"  {e:.4f}  router cost {c:6.1%}  {n}")


if __name__ == "__main__":
    main(sys.argv[1])
