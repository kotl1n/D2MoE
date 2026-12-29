"""The mixture router and the score weight beta, run through the library code (BlockPatch) on fake layers.

Metric: FFN output error / output variance on held-out tokens.

    python -I mixture_lib_lab.py /home/user/cache/qwen3/inputs.pt
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from d2moe import blocks as B  # noqa: E402

torch.set_num_threads(4)


class MLP(nn.Module):
    def __init__(self, w):
        super().__init__()
        H, N = w["down_proj"].shape
        self.gate_proj, self.up_proj = nn.Linear(H, N, bias=False), nn.Linear(H, N, bias=False)
        self.down_proj = nn.Linear(N, H, bias=False)
        for k, v in w.items():
            getattr(self, k).weight.data.copy_(v)
        self.requires_grad_(False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def main(path):
    blob = torch.load(path)
    layers = sorted(blob["x"]["fit"])
    mlps = [MLP(blob["w"][i]) for i in layers]
    N, H = mlps[0].gate_proj.weight.shape
    fit = {i: blob["x"]["fit"][i].float() for i in layers}
    test = {i: blob["x"]["test"][i][::2].float() for i in layers}
    stats = []
    for i, m in zip(layers, mlps):
        x = fit[i]
        a = B.neuron_acts(m, x)
        y = m(x)
        mu = y.mean(0)
        dn = m.down_proj.weight.norm(dim=0)
        stats.append(dict(m=a.mean(0), dn=dn, imp=a.abs().mean(0) * dn, Cin=x.T @ x / len(x),
                          Cout=(y - mu).T @ (y - mu) / len(x)))
    routers = [B.fit_sketch_router(m, s, H) for m, s in zip(mlps, stats)]
    layouts = [B.make_layout(s, 1, 0.13, "cpu") for s in stats]
    bases = [B.output_basis(s, "cpu", 256) for s in stats]
    mixes = {}
    for k in (4, 16):
        for rank in (64, 128):
            for inner in (256, 512, 1024):
                mixes[(k, rank, inner)] = [B.fit_mixture_router(m, fit[i], r, k=k, rank=rank, inner=inner)
                                           for i, m, r in zip(layers, mlps, routers)]
            print(f"fitted k={k} rank={rank}", flush=True)

    def error(**kw):
        errs = []
        for j, (i, m) in enumerate(zip(layers, mlps)):
            x = test[i]
            y = m(x)
            args = dict(mlps=[m], layout=[layouts[j]], bases=[bases[j]], name="n1", comp="tail", tail=256,
                        cascade=0.1, chunk=0)
            args.update(kw)
            args["routers"] = [kw["routers"][j]]
            with B.BlockPatch(**args):
                z = m(x)
            errs.append(((z - y).pow(2).sum(1).mean() / (y - y.mean(0)).pow(2).sum(1).mean()).item())
        return sum(errs) / len(errs)

    for frac in (0.4, 0.6):
        f = (frac - 0.13) / 0.87                   # share of the non-core neurons
        print(f"\n== active {frac:.0%}, cascade 10%, tail 256: FFN output error / output variance ==")
        for rank in (64, 128, 256):
            for beta in (1.0, 0.25):
                e = error(routers=routers, router="sketch", rank=rank, frac=f, beta=beta)
                print(f"  {e:.4f}  one basis   rank {rank:3d}                 beta {beta}", flush=True)
        for (k, rank, inner), r in mixes.items():
            for beta in (1.0, 0.25):
                e = error(routers=r, router="mixture", rank=rank, frac=f, beta=beta)
                print(f"  {e:.4f}  {k:2d} bases    rank {rank:3d}  inner {inner:4d}   beta {beta}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
