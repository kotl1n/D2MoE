"""Offline: does a mixture of local subspaces (one sketch basis per token cluster) beat one global basis?

Tokens are clustered by k-means on their leading principal coordinates; each cluster gets its own mean and
its own rank-r basis.  Per token the router cost is unchanged (only memory grows with the cluster count).

    python -I mixture_lab.py /home/user/cache/qwen3/inputs.pt
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from router_lab import Layer  # noqa: E402

torch.set_num_threads(2)


def kmeans(z, k, iters=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    cent = z[torch.randperm(len(z), generator=g)[:k]]
    for _ in range(iters):
        lab = torch.cdist(z, cent).argmin(1)
        cent = torch.stack([z[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
    return cent


def local_sketch(x, W, w, rank, shrink, C_all, n_all):
    """Weighted reduced-rank estimate of W x around this cluster's mean (covariance shrunk to the global one)."""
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
    return mu, Vr.T @ ihalf, W @ (half @ Vr)


def main(path):
    blob = torch.load(path)
    table = {}
    for i in sorted(blob["x"]["fit"]):
        L = Layer(blob["x"]["fit"][i], blob["x"]["test"][i], blob["w"][i])
        W = torch.cat([L.G, L.U])
        w = L.dn.sqrt().repeat(2)
        x_fit, x_test = L.x_fit, L.x_test
        y_test = x_test @ W.T
        mean_all = x_fit.mean(0)
        var = (y_test - mean_all @ W.T).pow(2).sum(0)
        dc = x_fit - mean_all
        C_all = dc.T @ dc / len(x_fit)
        # clustering coordinates: leading principal components, unit-normalised rows
        _, V = torch.linalg.eigh(C_all)
        lead = V[:, -32:]
        norm = lambda x: torch.nn.functional.normalize((x - mean_all) @ lead, dim=1)
        for rank in (64, 128):
            for k in (1, 4, 16):
                cent = kmeans(norm(x_fit), k) if k > 1 else None
                lab_fit = torch.cdist(norm(x_fit), cent).argmin(1) if k > 1 else torch.zeros(len(x_fit), dtype=int)
                lab_test = torch.cdist(norm(x_test), cent).argmin(1) if k > 1 else torch.zeros(len(x_test), dtype=int)
                pred = torch.empty_like(y_test)
                for j in range(k):
                    mine = lab_fit == j
                    mu, P, Q = local_sketch(x_fit[mine], W, w, rank, 256.0, C_all * 1.0, len(x_fit))
                    t = lab_test == j
                    pred[t] = (x_test[t] - mu) @ P.T @ Q.T + mu @ W.T
                share = ((y_test - pred).pow(2).sum(0) / var).mean().item()
                table.setdefault((rank, f"{k} clusters"), []).append(share)
        print("layer", i, "done", flush=True)
    for rank in (64, 128):
        print(f"\n== rank {rank}: unexplained share of pre-activation variance (held out) ==")
        for (r, name), v in table.items():
            if r == rank:
                print(f"  {sum(v) / len(v):.4f}  {name}   per layer: " + " ".join(f"{s:.3f}" for s in v))


if __name__ == "__main__":
    main(sys.argv[1])
