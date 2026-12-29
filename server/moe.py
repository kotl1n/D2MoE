"""SketchRoute: turn dense SwiGLU FFNs into a routed MoE without any gradient training.

Per layer:  core (always on) + K experts, chosen by co-activation clustering.
Router:     closed-form whitened low-rank estimate of gate/up pre-activations.
Skipped:    each neuron is replaced by its calibration mean (one shared bias vector).
"""
import torch, torch.nn.functional as F

H, N = 6656, 19968
EXPERT = 4334            # neurons per expert per layer -> 4.50B params over 52 layers
K = 4
CORE = N - K * EXPERT    # 2632 neurons -> 2.73B always-on core
SAMPLE = 4096


@torch.no_grad()
def calibrate(lm, calib):
    layers = lm.layers
    L = len(layers)
    st = [dict(C=torch.zeros(H, H, device="cuda"), m=torch.zeros(N, dtype=torch.float64, device="cuda"),
               absa=torch.zeros(N, dtype=torch.float64, device="cuda"), prof=[], n=0) for _ in range(L)]
    per_chunk = max(1, SAMPLE // len(calib))
    gen = torch.Generator().manual_seed(0)
    pick = None

    def hook(i):
        def f(mod, args, out):
            s = st[i]
            x = args[0].reshape(-1, H)
            xf = x.float()
            s["C"].addmm_(xf.T, xf)
            a = (F.silu(mod.gate_proj(x)) * mod.up_proj(x)).float()
            s["m"] += a.sum(0, dtype=torch.float64)
            s["absa"] += a.abs().sum(0, dtype=torch.float64)
            s["prof"].append(a[pick].half().cpu())
            s["n"] += x.shape[0]
        return f

    hs = [l.mlp.register_forward_hook(hook(i)) for i, l in enumerate(layers)]
    for j, row in enumerate(calib):
        pick = torch.randperm(calib.shape[1] - 1, generator=gen)[:per_chunk] + 1  # skip BOS
        lm(input_ids=row[None].cuda(), use_cache=False)
        if j % 16 == 0:
            print("calib", j, "/", len(calib), flush=True)
    for h in hs:
        h.remove()
    out = []
    for i, s in enumerate(st):
        dn = layers[i].mlp.down_proj.weight.float().norm(dim=0)
        m = (s["m"] / s["n"]).float()
        out.append(dict(C=(s["C"] / s["n"]).cpu(), m=m.cpu(), dn=dn.cpu(),
                        imp=((s["absa"] / s["n"]).float() * dn).cpu(),
                        prof=torch.cat(s["prof"]).T))       # neurons x sample
        s.clear()
    return out


def balanced_kmeans(X, k, size, iters=20, seed=0):
    """Spherical k-means with exact cluster sizes (largest-margin-first assignment)."""
    X = F.normalize(X, dim=1)
    g = torch.Generator().manual_seed(seed)
    cent = X[torch.randperm(len(X), generator=g)[:1].item()][None]
    for _ in range(k - 1):                                   # farthest-point init
        far = (X @ cent.T).max(1).values.argmin()
        cent = torch.cat([cent, X[far][None]])
    for _ in range(iters):
        sim = X @ cent.T
        lab = torch.full((len(X),), -1, device=X.device)
        cap = torch.full((k,), size, device=X.device)
        rest = torch.arange(len(X), device=X.device)
        s = sim.clone()
        while len(rest):
            s[:, cap == 0] = -1e9
            top = s[rest].topk(2, 1) if (cap > 0).sum() > 1 else None
            if top is None:
                lab[rest] = cap.argmax()
                break
            want = top.indices[:, 0]
            margin = top.values[:, 0] - top.values[:, 1]
            for c in range(k):
                cand = rest[want == c]
                if len(cand) == 0:
                    continue
                order = margin[want == c].argsort(descending=True)[: int(cap[c])]
                lab[cand[order]] = c
                cap[c] -= len(order)
            rest = rest[lab[rest] < 0]
        cent = F.normalize(torch.stack([X[lab == c].mean(0) for c in range(k)]), dim=1)
    return lab


@torch.no_grad()
def build(lm, stats, rank):
    """Expert assignment and router matrices. group[i] = -1 (core) or expert id."""
    out = []
    for i, s in enumerate(stats):
        mlp = lm.layers[i].mlp
        C = s["C"].cuda()
        C += torch.eye(H, device="cuda") * (C.diagonal().mean() * 1e-4)
        e, V = torch.linalg.eigh(C)
        e = e.clamp_min(e.max() * 1e-7)
        half, ihalf = (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T
        W = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight]).float()
        w = s["dn"].cuda().sqrt().repeat(2)[:, None]
        B = (W * w) @ half
        _, Ev = torch.linalg.eigh(B.T @ B)
        Vr = Ev[:, -rank:]
        P = Vr.T @ ihalf                      # rank x H
        Q = W @ (half @ Vr)                   # 2N x rank

        imp = s["imp"].cuda()
        core = imp.topk(CORE).indices
        group = torch.full((N,), -2, device="cuda")
        group[core] = -1
        rest = (group == -2).nonzero().squeeze(1)
        prof = s["prof"].cuda().float()
        prof = (prof - s["m"].cuda()[:, None]).abs() * s["dn"].cuda()[:, None]
        X = prof[rest]
        X = X - X.mean(0)                     # remove the "everyone is loud on this token" axis
        group[rest] = balanced_kmeans(X, K, EXPERT)
        tv = (W @ half).pow(2).sum(1)         # total variance of each pre-activation
        out.append(dict(P=P, Q=Q, tv=tv, group=group, m=s["m"].cuda(), dn=s["dn"].cuda()))
        if i % 13 == 0:
            print("build layer", i, flush=True)
    return out


class Patch:
    """Swap FFN forwards for a simulated sparse MoE (numerically the same computation).

    mode: 'experts' (core + top-k of K experts) | 'neurons' (top fraction) | 'blocks'
    router: 'sketch' | 'oracle'
    """

    def __init__(self, lm, routers, mode, router="sketch", k=1, frac=0.5, fill="mean", nblocks=128,
                 rank=512, unc=0.0,
                 tail=0, eps=0.0, only=None):
        self.lm, self.routers = lm, routers
        self.tail, self.eps, self.only = tail, eps, only
        self.log = []
        self.rank, self.unc = rank, unc
        self.mode, self.router, self.k, self.frac, self.fill, self.nb = mode, router, k, frac, fill, nblocks

    def __enter__(self):
        for i, layer in enumerate(self.lm.layers):
            f = self.frac[i] if isinstance(self.frac, list) else self.frac
            e = self.eps[i] if isinstance(self.eps, list) else self.eps
            if self.only is None or i in self.only:
                layer.mlp.forward = self.make(layer.mlp, self.routers[i], f, e)
        return self

    def __exit__(self, *a):
        for layer in self.lm.layers:
            layer.mlp.__dict__.pop("forward", None)

    def make(self, mlp, r, frac, eps):
        def fwd(x):
            shape = x.shape
            x2 = x.reshape(-1, H)
            a = F.silu(mlp.gate_proj(x2)) * mlp.up_proj(x2)
            m = r["m"]
            if self.router == "oracle":
                score = (a.float() - m).abs() * r["dn"]
            else:
                P, Q = r["P"][-self.rank:], r["Q"][:, -self.rank:]
                y = (x2.float() @ P.T) @ Q.T
                g, u = y[:, :N], y[:, N:]
                rv = (r["tv"] - (Q * Q).sum(1)).clamp_min(0)
                vg, vu = rv[:N], rv[N:]
                if self.router == "gate":      # exact gate_proj, sketched up_proj
                    g, vg = mlp.gate_proj(x2).float(), 0
                sg = F.silu(g)
                e2 = (sg * u - m) ** 2
                if self.unc:                   # expected error under router uncertainty
                    e2 = e2 + self.unc * (sg ** 2 * vu + u ** 2 * vg + vg * vu)
                score = e2.sqrt() * r["dn"]
                ahat = sg * u
            if self.mode == "neurons" and eps:
                # per-token adaptive budget: smallest set holding (1 - eps) of the predicted energy
                e = score ** 2
                top, idx = e.sort(1, descending=True)
                need = (top.cumsum(1) < (1 - eps) * e.sum(1, keepdim=True)).sum(1) + 1
                keep = torch.zeros_like(score, dtype=torch.bool)
                keep.scatter_(1, idx, torch.arange(N, device=x.device)[None] < need[:, None])
                self.log.append(need.float().mean().item() / N)
            elif self.mode == "neurons":
                keep = torch.zeros_like(score, dtype=torch.bool)
                keep.scatter_(1, score.topk(int(frac * N), 1).indices, True)
            elif self.mode == "experts":
                g = r["group"]
                es = torch.stack([(score[:, g == e] ** 2).sum(1) for e in range(K)], 1)
                chosen = torch.zeros_like(es, dtype=torch.bool)
                if eps:    # per-token number of experts (0..K) covering (1 - eps) of predicted energy
                    top, idx = es.sort(1, descending=True)
                    core_e = (score[:, g < 0] ** 2).sum(1, keepdim=True)
                    have = core_e + torch.cat([torch.zeros_like(core_e), top.cumsum(1)[:, :-1]], 1)
                    take = have < (1 - eps) * (core_e + es.sum(1, keepdim=True))
                    chosen.scatter_(1, idx, take)
                    self.log.append(take.sum(1).float().mean().item())
                else:
                    chosen.scatter_(1, es.topk(self.k, 1).indices, True)
                keep = torch.ones_like(score, dtype=torch.bool)
                keep[:, g >= 0] = chosen[:, g[g >= 0]]
            else:  # blocks: many small co-activation experts
                order = r["order"]
                bs = N // self.nb
                bsco = (score[:, order][:, : bs * self.nb] ** 2).view(len(x2), self.nb, bs).sum(2)
                chosen = torch.zeros_like(bsco, dtype=torch.bool)
                chosen.scatter_(1, bsco.topk(int(frac * self.nb), 1).indices, True)
                keep = torch.zeros_like(score, dtype=torch.bool)
                keep[:, order[: bs * self.nb]] = chosen.repeat_interleave(bs, 1)
            skip = m.to(a.dtype) if self.fill == "mean" else 0
            out = mlp.down_proj(torch.where(keep, a, skip))
            if self.tail:
                # soft tail: skipped neurons still contribute through a low-rank output path
                rest = torch.where(keep, 0.0, ahat - m).to(out.dtype)
                U = r["U"][:, -self.tail:]
                out = out + ((mlp.down_proj(rest).float() @ U) @ U.T).to(out.dtype)
            return out.reshape(shape)
        return fwd


@torch.no_grad()
def block_order(stats, routers, nblocks=128):
    """Order neurons so that consecutive runs of N//nblocks form co-activating micro-experts."""
    for s, r in zip(stats, routers):
        prof = s["prof"].cuda().float()
        X = (prof - s["m"].cuda()[:, None]).abs() * s["dn"].cuda()[:, None]
        X = X - X.mean(0)
        lab = balanced_kmeans(X, nblocks, N // nblocks, iters=8)
        r["order"] = lab.argsort()
