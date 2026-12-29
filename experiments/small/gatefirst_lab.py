"""Offline: exact gate for every neuron, only `up` is sketched.  Which basis and rank does the sketch need?

    python -I gatefirst_lab.py /home/user/cache/qwen3/inputs.pt
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade_lab import evaluate, select  # noqa: E402
from router_lab import Layer  # noqa: E402

torch.set_num_threads(2)


def up_sketch(L, rank, weight):
    """Low-rank whitened estimate of U x alone, rows weighted by `weight`."""
    C = L.C + torch.eye(L.H) * (L.C.diagonal().mean() * 1e-4)
    e, V = torch.linalg.eigh(C)
    e = e.clamp_min(e.max() * 1e-7)
    half, ihalf = (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T
    B = (L.U * weight[:, None]) @ half
    _, Ev = torch.linalg.eigh(B.T @ B)
    Vr = Ev[:, -rank:]
    P = Vr.T @ ihalf
    Q = L.U @ (half @ Vr)
    vu = ((L.U @ L.C * L.U).sum(1) - (Q * Q).sum(1)).clamp_min(1e-12)
    return P, Q, vu


def int8_rows(W):
    """Symmetric per-row int8 quantisation (returned dequantised)."""
    s = W.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    return (W / s).round() * s


def int_blocks(W, bits=4, group=32):
    """Symmetric quantisation with one scale per `group` consecutive weights (returned dequantised)."""
    g = W.reshape(W.shape[0], -1, group)
    s = g.abs().amax(2, keepdim=True).clamp_min(1e-12) / (2 ** (bits - 1) - 1)
    return ((g / s).round() * s).reshape(W.shape)


def main(path, int8=False, quant=None):
    blob = torch.load(path)
    table = {}
    for i in sorted(blob["x"]["fit"]):
        L = Layer(blob["x"]["fit"][i], blob["x"]["test"][i], blob["w"][i])
        D = blob["w"][i]["down_proj"]
        x = L.x_test
        g, u_true = x @ L.G.T, x @ L.U.T
        sg = F.silu(g)
        a = sg * u_true
        if int8:                                   # gate computed with quantised weights, reused for the chosen neurons
            Gq = int8_rows(L.G) if quant is None else int_blocks(L.G, quant)
            sg = F.silu(x @ Gq.T)
            y = a @ D.T
            err = ((sg * u_true - a) @ D.T).pow(2).sum(1).mean() / (y - y.mean(0)).pow(2).sum(1).mean()
            table.setdefault((1.0, f"dense with int{quant or 8} gate"), []).append((err.item(), 1.0))
        for rank in () if "--short" in sys.argv else (0, 16, 64) if quant else (0, 16, 32, 64, 128):
            for name, w in (("dn", L.dn),) if int8 or rank == 0 else (("dn", L.dn), ("gate strength", L.sens_u)):
                if rank:
                    P, Q, vu = up_sketch(L, rank, w)
                    u = (x @ P.T) @ Q.T
                else:                                    # no router at all: only the variance of up is known
                    vu = (L.U @ L.C * L.U).sum(1)
                    u = torch.zeros_like(sg)
                mean = sg * u
                energy = (sg ** 2 * (u ** 2 + vu) - 2 * L.m * mean + L.m ** 2).clamp_min(0) * L.dn ** 2
                cost = rank * (L.H + L.N) / (3 * L.N * L.H) + 1 / 3
                for frac in (0.35, 0.5, 0.65):
                    keep = select(L, energy, frac)
                    fill = mean
                    kept = sg * u_true if int8 else a           # what the runtime computes for the chosen ones
                    out = fill.clone().scatter_(1, keep, kept.gather(1, keep))
                    err = ((out - a) @ D.T).pow(2).sum(1).mean()
                    y = a @ D.T
                    table.setdefault((frac, f"r{rank} basis={name}"), []).append(
                        ((err / (y - y.mean(0)).pow(2).sum(1).mean()).item(), cost + 2 * frac / 3))
        for frac in (0.35, 0.5, 0.65):
            table.setdefault((frac, "oracle"), []).append(
                (evaluate(L, D, a, select(L, L.E_test, frac), L.m.expand_as(a)), frac))
        print("layer", i, "done", flush=True)
    for frac in (0.35, 0.5, 0.65, 1.0) if "--short" not in sys.argv else (1.0,):
        if not any(f == frac for f, n in table):
            continue
        print(f"\n== active {frac:.0%}: FFN output error / output variance ==")
        rows = sorted((sum(e for e, c in v) / len(v), sum(c for e, c in v) / len(v), n)
                      for (f, n), v in table.items() if f == frac)
        for e, c, n in rows:
            print(f"  {e:.4f}  cost {c:6.1%}  {n}")


if __name__ == "__main__":
    bits = int(sys.argv[sys.argv.index("--bits") + 1]) if "--bits" in sys.argv else None
    main(sys.argv[1], "--int8" in sys.argv or bits is not None, bits)
