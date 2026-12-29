"""Offline: exact `up` for every neuron, only the gate is sketched ("up first") against "gate first".

In SwiGLU a = silu(g) u the gate is the easy part to sketch: silu flattens every error on the negative side,
while u enters linearly.  Also tried: int8 `up`, a basis fitted to the gate alone, and a second look that
computes the exact gate for a margin of extra candidates.

    python -I upfirst_lab.py /home/user/cache/qwen3/inputs.pt
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade_lab import evaluate, select  # noqa: E402
from gatefirst_lab import int8_rows, int_blocks  # noqa: E402
from router_lab import Layer  # noqa: E402

torch.set_num_threads(4)
NODES = ((-1.7320508, 1 / 6), (0.0, 2 / 3), (1.7320508, 1 / 6))


def one_side(L, W, rank):
    """Low-rank whitened sketch of W x alone."""
    C = L.C + torch.eye(L.H) * (L.C.diagonal().mean() * 1e-4)
    e, V = torch.linalg.eigh(C)
    e = e.clamp_min(e.max() * 1e-7)
    half, ihalf = (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T
    B = (W * L.dn[:, None]) @ half
    _, Ev = torch.linalg.eigh(B.T @ B)
    Vr = Ev[:, -rank:]
    P, Q = Vr.T @ ihalf, W @ (half @ Vr)
    return P, Q, ((W @ L.C * W).sum(1) - (Q * Q).sum(1)).clamp_min(1e-12)


def gate_scores(L, gh, vg, u):
    """Posterior mean and importance when u is exact and g ~ N(gh, vg)."""
    sd = vg.sqrt()
    m1 = m2 = 0
    for node, weight in NODES:
        s = F.silu(gh + sd * node)
        m1, m2 = m1 + weight * s, m2 + weight * s * s
    mean = m1 * u
    return mean, (m2 * u ** 2 - 2 * L.m * mean + L.m ** 2) * L.dn ** 2


def main(path):
    blob = torch.load(path)
    table = {}
    for i in sorted(blob["x"]["fit"]):
        L = Layer(blob["x"]["fit"][i], blob["x"]["test"][i], blob["w"][i])
        D = blob["w"][i]["down_proj"]
        x = L.x_test[::2]
        g, u = x @ L.G.T, x @ L.U.T
        a = F.silu(g) * u
        u8 = x @ int8_rows(L.U).T
        u4 = x @ int_blocks(L.U, 4).T                          # int4 (one scale per 32 weights), routing only
        y = a @ D.T
        table.setdefault((1.0, "dense with int8 up"), []).append(
            (((F.silu(g) * u8 - a) @ D.T).pow(2).sum(1).mean() / (y - y.mean(0)).pow(2).sum(1).mean()).item())
        for rank in (16, 64):
            Pj, Qj, vgj, *_ = L.sketch(rank, "dn")                     # joint basis: gate rows then up rows
            joint = ((x @ Pj.T) @ Qj[: L.N].T, vgj)
            P, Q, vg = one_side(L, L.G, rank)
            alone = ((x @ P.T) @ Q.T, vg)
            for name, (gh, var), uu in (("gate basis", alone, u), ("joint basis", joint, u),
                                        ("gate basis, int8 up", alone, u8), ("gate basis, int4 routing", alone, u4)):
                mean, energy = gate_scores(L, gh, var, uu)
                for frac in (0.35, 0.5, 0.65):
                    keep = select(L, energy, frac)
                    kept = F.silu(g) * (u8 if "int4" in name else uu)   # what the runtime computes for the chosen
                    out = mean.clone().scatter_(1, keep, kept.gather(1, keep))
                    err = ((out - a) @ D.T).pow(2).sum(1).mean()
                    table.setdefault((frac, f"up first r{rank} {name}"), []).append(
                        (err / (y - y.mean(0)).pow(2).sum(1).mean()).item())
                    # second look: exact gate for a margin of extra candidates
                    cand = select(L, energy, min(1.0, frac + 0.1))
                    exact = kept.gather(1, cand)
                    score = torch.full_like(energy, -1.0).scatter_(1, cand, (exact - L.m[cand]) ** 2 * L.dn[cand] ** 2)
                    keep2 = select(L, score, frac)
                    out = mean.clone().scatter_(1, cand, exact).scatter_(1, keep2, kept.gather(1, keep2))
                    err = ((out - a) @ D.T).pow(2).sum(1).mean()
                    table.setdefault((frac, f"up first r{rank} {name}, +10% gates"), []).append(
                        (err / (y - y.mean(0)).pow(2).sum(1).mean()).item())
        for frac in (0.35, 0.5, 0.65):
            table.setdefault((frac, "oracle, mean fill"), []).append(
                evaluate(L, D, a, select(L, L.E_test[::2], frac), L.m.expand_as(a)))
        print("layer", i, "done", flush=True)
    for frac in (0.35, 0.5, 0.65, 1.0):
        print(f"\n== active {frac:.0%}: FFN output error / output variance (mean over layers) ==")
        for v, n in sorted((sum(v) / len(v), n) for (f, n), v in table.items() if f == frac):
            print(f"  {v:.4f}  {n}")


if __name__ == "__main__":
    main(sys.argv[1])
