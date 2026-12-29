"""Offline comparison of routers for neuron-level selection (no model forward needed, see collect.py).

Metric: share of contribution energy ((a - mean) * |d|)^2 that the router's choice fails to keep, per token,
on held-out text.  "oracle" is the same with the true activations.

    python -I router_lab.py /home/user/cache/qwen3/inputs.pt
"""
import sys

import torch
import torch.nn.functional as F

torch.set_num_threads(2)
CORE = 0.13
GH_X = torch.tensor([-2.8569700, -1.3556262, 0.0, 1.3556262, 2.8569700])       # 5-point Gauss-Hermite for N(0,1)
GH_W = torch.tensor([0.0112574, 0.2220759, 0.5333333, 0.2220759, 0.0112574])


class Layer:
    def __init__(self, x_fit, x_test, w):
        self.G, self.U, D = w["gate_proj"], w["up_proj"], w["down_proj"]
        self.dn = D.norm(dim=0)
        self.N, self.H = self.G.shape
        self.x_fit, self.x_test = x_fit.float(), x_test.float()
        g, u = self.x_fit @ self.G.T, self.x_fit @ self.U.T
        sg = F.silu(g)
        a = sg * u
        self.m = a.mean(0)
        self.imp = a.abs().mean(0) * self.dn
        # sensitivity of the neuron's contribution to errors in g and in u, over the fit tokens
        ds = torch.sigmoid(g) * (1 + g * (1 - torch.sigmoid(g)))
        self.sens_g = self.dn * (u * ds).pow(2).mean(0).sqrt()
        self.sens_u = self.dn * sg.pow(2).mean(0).sqrt()
        self.C = self.x_fit.T @ self.x_fit / len(self.x_fit)
        self.E_fit = ((a - self.m) * self.dn) ** 2
        at = F.silu(self.x_test @ self.G.T) * (self.x_test @ self.U.T)
        self.E_test = ((at - self.m) * self.dn) ** 2
        self.core = self.imp.topk(int(CORE * self.N)).indices

    def lost(self, score, frac):
        """Share of test energy not kept when the core and the best-scored other neurons are computed."""
        s = score.clone()
        s[:, self.core] = float("inf")
        keep = s.topk(round(frac * self.N), 1).indices
        return 1 - (self.E_test.gather(1, keep).sum(1) / self.E_test.sum(1)).mean().item()

    # ---- sketch: [g; u] ~= Q (P x), the basis minimising the weighted pre-activation error
    def sketch(self, rank, weight="dn"):
        C = self.C + torch.eye(self.H) * (self.C.diagonal().mean() * 1e-4)
        e, V = torch.linalg.eigh(C)
        e = e.clamp_min(e.max() * 1e-7)
        half, ihalf = (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T
        W = torch.cat([self.G, self.U])
        if weight == "dn":
            w = self.dn.sqrt().repeat(2)
        elif weight == "sens":
            w = torch.cat([self.sens_g, self.sens_u])
        elif weight == "none":
            w = torch.ones(2 * self.N)
        B = (W * w[:, None]) @ half
        _, Ev = torch.linalg.eigh(B.T @ B)
        Vr = Ev[:, -rank:]
        P = Vr.T @ ihalf
        Q = W @ (half @ Vr)
        cov_full_g = (self.G @ self.C * self.G).sum(1)
        cov_full_u = (self.U @ self.C * self.U).sum(1)
        cov_full_gu = (self.G @ self.C * self.U).sum(1)
        Qg, Qu = Q[: self.N], Q[self.N:]
        vg = (cov_full_g - (Qg * Qg).sum(1)).clamp_min(1e-12)
        vu = (cov_full_u - (Qu * Qu).sum(1)).clamp_min(1e-12)
        cgu = cov_full_gu - (Qg * Qu).sum(1)
        return P, Q, vg, vu, cgu

    def sketch_acts(self, x, P, Q):
        y = (x @ P.T) @ Q.T
        return y[:, : self.N], y[:, self.N:]


def score_plain(L, g, u, vg, vu, unc):
    sg = F.silu(g)
    return (((sg * u - L.m) ** 2 + unc * (sg ** 2 * vu + u ** 2 * vg + vg * vu)) * L.dn ** 2)


def score_bayes(L, g, u, vg, vu, cgu):
    """E[(silu(g) u - m)^2] for (g, u) ~ Gaussian around the sketch estimate with the residual covariance."""
    sd_g = vg.sqrt()
    slope = cgu / vg
    cond = (vu - cgu ** 2 / vg).clamp_min(0)
    out = 0
    for x, w in zip(GH_X, GH_W):
        gg = g + sd_g * x
        sg = F.silu(gg)
        mu = u + slope * (sd_g * x)
        out = out + w * (sg ** 2 * (mu ** 2 + cond) - 2 * L.m * sg * mu + L.m ** 2)
    return out * L.dn ** 2


def ridge(A, B, lam=1e-3):
    A = A.double()
    A += torch.eye(len(A), dtype=A.dtype) * (A.diagonal().mean() * lam)
    return torch.linalg.solve(A, B.double()).float()


def energy_router(L, P, delta=1e-9):
    """Ridge regression of log per-neuron energy (share of the token total) on [1, z, z^2 - 1]."""
    def phi(x):
        z = x @ P.T
        return torch.cat([torch.ones(len(x), 1), z, z * z - 1], 1)
    share = L.E_fit / L.E_fit.sum(1, keepdim=True)
    f = phi(L.x_fit)
    W = ridge(f.T @ f, f.T @ torch.log(share + delta))
    return lambda x: phi(x) @ W


def calibrated(L, base_scores, lam=1e-3):
    """Per-neuron ridge regression of log energy share on a few score variants (tiny extra cost)."""
    share = L.E_fit / L.E_fit.sum(1, keepdim=True)
    y = torch.log(share + 1e-9)
    feats = base_scores(L.x_fit)                                      # list of T x N
    F_ = torch.stack([torch.ones_like(feats[0])] + feats, 2)          # T x N x k
    A = torch.einsum("tnk,tnl->nkl", F_, F_).double()
    b = torch.einsum("tnk,tn->nk", F_, y).double()
    k = A.shape[-1]
    A += torch.eye(k, dtype=torch.float64) * (A.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * lam)
    W = torch.linalg.solve(A, b[..., None])[..., 0].float()           # N x k

    def apply(x):
        feats = base_scores(x)
        out = W[:, 0].expand(len(x), -1).clone()
        for j, f in enumerate(feats):
            out += f * W[:, j + 1]
        return out
    return apply


def main(path):
    blob = torch.load(path)
    layers = sorted(blob["x"]["fit"])
    fracs = (0.6, 0.8)
    table = {}

    def add(name, i, score):
        for f in fracs:
            table.setdefault((name, f), []).append(L.lost(score, f))

    for i in layers:
        L = Layer(blob["x"]["fit"][i], blob["x"]["test"][i], blob["w"][i])
        add("oracle", i, L.E_test)
        add("static (by mean importance)", i, L.imp.expand(len(L.x_test), -1))
        for rank in (64, 128, 256):
            for weight in ("dn", "sens", "none"):
                P, Q, vg, vu, cgu = L.sketch(rank, weight)
                g, u = L.sketch_acts(L.x_test, P, Q)
                add(f"sketch r{rank} {weight} unc0.3", i, score_plain(L, g, u, vg, vu, 0.3))
                add(f"sketch r{rank} {weight} bayes", i, score_bayes(L, g, u, vg, vu, cgu))
                if weight == "dn":
                    add(f"sketch r{rank} {weight} unc0", i, score_plain(L, g, u, vg, vu, 0.0))
                    add(f"sketch r{rank} {weight} unc1", i, score_plain(L, g, u, vg, vu, 1.0))
            P, Q, vg, vu, cgu = L.sketch(rank, "sens")
            en = energy_router(L, P)
            add(f"energy r{rank}", i, en(L.x_test))

            def feats(x, P=P, Q=Q, vg=vg, vu=vu, cgu=cgu):
                g, u = L.sketch_acts(x, P, Q)
                return [torch.log(score_bayes(L, g, u, vg, vu, cgu) + 1e-12)]
            add(f"sketch r{rank} sens bayes+calib", i, calibrated(L, feats)(L.x_test))

            def feats2(x, P=P, Q=Q, vg=vg, vu=vu, cgu=cgu, en=en):
                g, u = L.sketch_acts(x, P, Q)
                return [torch.log(score_bayes(L, g, u, vg, vu, cgu) + 1e-12), en(x)]
            add(f"sketch r{rank} sens bayes+energy", i, calibrated(L, feats2)(L.x_test))
        # exact gate, sketched up
        P, Q, vg, vu, cgu = L.sketch(128, "sens")
        g = L.x_test @ L.G.T
        _, u = L.sketch_acts(L.x_test, P, Q)
        add("exact gate + sketch up r128", i, score_plain(L, g, u, torch.zeros_like(vg), vu, 0.3))
        print("layer", i, "done", flush=True)

    for f in fracs:
        print(f"\n== active {f:.0%}: energy lost (mean over layers {layers}) ==")
        rows = [(sum(v) / len(v), n) for (n, ff), v in table.items() if ff == f]
        for v, n in sorted(rows):
            print(f"  {v:.4f}  {n}")


if __name__ == "__main__":
    main(sys.argv[1])
