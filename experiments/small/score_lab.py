"""Offline: which importance score goes with posterior-mean compensation?

Skipping a neuron whose activation is filled with its posterior mean costs Var(a | z), not E[(a - m)^2].
score = |d|^2 (Var + beta (E[a | z] - m)^2) is tried for several beta, with the fill applied through a
rank-limited output basis as the runtime does it (tail = 0 means mean fill).

    python -I score_lab.py /home/user/cache/qwen3/inputs.pt
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade_lab import bayes, select  # noqa: E402
from router_lab import Layer  # noqa: E402

torch.set_num_threads(2)


def error(DV, total, a, m, keep, fill, tail):
    """Output error / output variance: chosen neurons exact, the rest m + tail-projected (fill - m).
    DV = down^T in the basis of output principal directions (ascending), so the tail is its last columns."""
    mask = torch.zeros(a.shape, dtype=torch.bool).scatter_(1, keep, True)
    skipped = torch.where(mask, 0.0, a - m) @ DV
    if tail:
        skipped[:, -tail:] -= torch.where(mask, 0.0, fill - m) @ DV[:, -tail:]
    return (skipped.pow(2).sum(1).mean() / total).item()


def main(path):
    blob = torch.load(path)
    layers = sorted(blob["x"]["fit"])
    table = {}
    for i in layers:
        L = Layer(blob["x"]["fit"][i], blob["x"]["test"][i], blob["w"][i])
        D = blob["w"][i]["down_proj"]
        x = L.x_test[::3]
        g_true, u_true = x @ L.G.T, x @ L.U.T
        a = F.silu(g_true) * u_true
        y_fit = (F.silu(L.x_fit @ L.G.T) * (L.x_fit @ L.U.T)) @ D.T
        dy = y_fit - y_fit.mean(0)
        _, V = torch.linalg.eigh(dy.T @ dy)
        DV = D.T @ V
        y = a @ DV
        total = (y - y.mean(0)).pow(2).sum(1).mean()
        for rank in (128,):
            P, Q, vg, vu, cgu = L.sketch(rank, "dn")
            g, u = L.sketch_acts(x, P, Q)
            mean, en = bayes(L, g, u, vg, vu, cgu, 3)
            offset = (mean - L.m) ** 2 * L.dn ** 2
            var = (en - offset).clamp_min(0)
            for tail in (0, 128, 256, 512):
                for beta in (0.0, 0.1, 0.25, 0.5, 1.0):
                    score = var + beta * offset
                    for frac in (0.4, 0.6, 0.8):
                        cand = select(L, score, min(1.0, frac + 0.1))
                        slope = cgu / vg.clamp_min(1e-12)
                        cond = (vu - cgu * slope).clamp_min(0)
                        gc = g_true.gather(1, cand)
                        uc = u.gather(1, cand) + slope[cand] * (gc - g.gather(1, cand))
                        mc = F.silu(gc) * uc
                        ec = (F.silu(gc) ** 2 * cond[cand] + beta * (mc - L.m[cand]) ** 2) * L.dn[cand] ** 2
                        second = torch.full_like(score, -1.0).scatter_(1, cand, ec)
                        fill = mean.clone().scatter_(1, cand, mc)
                        table.setdefault((frac, rank, tail, f"beta {beta}"), []).append(
                            error(DV, total, a, L.m, select(L, second, frac), fill, tail))
        print("layer", i, "done", flush=True)

    for frac in (0.4, 0.6, 0.8):
        for rank in (128,):
            print(f"\n== active {frac:.0%}, router rank {rank}, cascade 10%: FFN output error / output variance ==")
            betas = sorted({k[3] for k in table}, key=lambda s: float(s.split()[1]))
            print("   tail " + "".join(f"{b:>11}" for b in betas))
            for tail in (0, 128, 256, 512):
                vals = [sum(table[(frac, rank, tail, b)]) / len(layers) for b in betas]
                print(f"  {tail:5d} " + "".join(f"{v:11.4f}" for v in vals))


if __name__ == "__main__":
    main(sys.argv[1])
