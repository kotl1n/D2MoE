"""Offline: can cheap non-linear features of the sketch z predict what the linear sketch misses?

The router estimates the pre-activations as Q z (z = P x).  Whatever is left, e = W x - Q z, is linearly
uncorrelated with z by construction, but x is not Gaussian, so E[e | z] may still be non-zero.  Here e is
ridge-regressed on random silu features of z (closed form) and compared with simply spending the same
per-neuron cost on a larger rank.

    python -I nonlinear_lab.py /home/user/cache/qwen3/inputs.pt
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from router_lab import Layer, ridge  # noqa: E402

torch.set_num_threads(2)


def features(kind, z, zfit, n, seed=0):
    """`n` non-linear features of the sketch, scaled with statistics of the fit tokens."""
    g = torch.Generator().manual_seed(seed)
    mu, sd = zfit.mean(0), zfit.std(0).clamp_min(1e-6)
    zs = (z - mu) / sd
    if kind == "rand":                                  # random ridge features
        R = torch.randn(n, z.shape[1], generator=g) / z.shape[1] ** 0.5
        b = torch.randn(n, generator=g)
        phi = F.silu(zs @ R.T + b)
    elif kind == "square":                              # squares of the leading components and the norm
        lead = zs[:, -(n - 1):] ** 2
        phi = torch.cat([lead, zs.pow(2).sum(1, keepdim=True).sqrt()], 1)
    elif kind == "abs":
        phi = torch.cat([zs[:, -(n - 1):].abs(), zs.pow(2).sum(1, keepdim=True).sqrt()], 1)
    return torch.cat([torch.ones(len(z), 1), phi], 1)


def main(path):
    blob = torch.load(path)
    table = {}
    for i in sorted(blob["x"]["fit"]):
        L = Layer(blob["x"]["fit"][i], blob["x"]["test"][i], blob["w"][i])
        W = torch.cat([L.G, L.U])
        y_fit, y_test = L.x_fit @ W.T, L.x_test @ W.T
        var = (y_test - y_fit.mean(0)).pow(2).sum(0)
        for rank in (64, 128):
            P, Q, *_ = L.sketch(rank, "dn")
            zf, zt = L.x_fit @ P.T, L.x_test @ P.T
            e_fit, e_test = y_fit - zf @ Q.T, y_test - zt @ Q.T
            base = (e_test.pow(2).sum(0) / var).mean().item()
            table.setdefault((rank, "linear sketch"), []).append(base)
            for extra in (32, 128):
                P2, Q2, *_ = L.sketch(rank + extra, "dn")
                bigger = y_test - (L.x_test @ P2.T) @ Q2.T
                table.setdefault((rank, f"+{extra} more sketch directions"), []).append(
                    (bigger.pow(2).sum(0) / var).mean().item())
                for kind in ("rand", "square", "abs"):
                    if kind != "rand" and extra > rank:
                        continue
                    ff, ft = features(kind, zf, zf, extra), features(kind, zt, zf, extra)
                    B = ridge(ff.T @ ff, ff.T @ e_fit, 1e-2)
                    table.setdefault((rank, f"+{extra} {kind} features"), []).append(
                        ((e_test - ft @ B).pow(2).sum(0) / var).mean().item())
        print("layer", i, "done", flush=True)
    for rank in (64, 128):
        print(f"\n== rank {rank}: unexplained share of pre-activation variance (held out) ==")
        for (r, name), v in table.items():
            if r == rank:
                print(f"  {sum(v) / len(v):.4f}  {name}")


if __name__ == "__main__":
    main(sys.argv[1])
