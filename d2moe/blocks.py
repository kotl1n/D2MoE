"""Block-sparse MoE conversion of dense GLU feed-forward layers, without gradient training.

A dense FFN is  y = D (act(G x) * (U x)).  Its neurons are reordered into co-activating blocks
(micro-experts).  Per token a router picks the blocks to compute; the others are replaced by their
mean activation plus an optional linear compensation.  Everything is fitted in closed form from
activation statistics of a calibration pass.

Works with any model whose layers expose mlp.gate_proj / up_proj / down_proj (Llama, Qwen, Mistral,
SmolLM, Muse, ...).  `BlockPatch` simulates the sparse computation by masking, so its outputs are
exactly what a sparse runtime would produce; `cost()` counts the multiply-adds such a runtime needs.
"""
import contextlib

import torch
import torch.nn.functional as F


def activation(mlp):
    return getattr(mlp, "act_fn", F.silu)


def neuron_acts(mlp, x):
    return activation(mlp)(mlp.gate_proj(x)) * mlp.up_proj(x)


# 5-point Gauss-Hermite rule for a standard normal variable: (node, weight)
_QUAD = ((-2.8569700, 0.0112574), (-1.3556262, 0.2220759), (0.0, 0.5333333), (1.3556262, 0.2220759),
         (2.8569700, 0.0112574))


def posterior(act, g, u, vg, vu, cgu, m):
    """Mean and E[(a - m)^2] of a neuron's activation a = act(g') u' when the true pre-activations
    (g', u') are Gaussian around the router's estimate (g, u) with residual (co)variance vg, vu, cgu."""
    sd_g, sd_u, rho = vg.sqrt(), vu.sqrt(), correlation(vg, vu, cgu)
    cond = vu * (1 - rho * rho)
    mean = second = 0
    for node, weight in _QUAD:
        s = act(g + sd_g * node)
        mu = u + rho * sd_u * node                       # E[u' | g']
        mean = mean + weight * s * mu
        second = second + weight * s * s * (mu * mu + cond)
    return mean, (second - 2 * m * mean + m * m).clamp_min(0)


def correlation(vg, vu, cgu):
    """Residual correlation of the gate and up estimates (bounded: the inputs carry rounding noise)."""
    return (cgu / (vg * vu).sqrt().clamp_min(1e-12)).clamp(-0.99, 0.99)


# ---------------------------------------------------------------- calibration, pass 1

@torch.no_grad()
def collect_stats(model_fwd, mlps, batches, sample=4096, covariances=True, seed=0, inputs=0):
    """Per layer: mean activation, importance, down-column norms, sampled activation profiles,
    (optionally) input second moment and centred output covariance, and `inputs` sampled FFN inputs
    (the training set of fit_mixture_router)."""
    n_layers = len(mlps)
    dev = mlps[0].down_proj.weight.device
    N, H = mlps[0].gate_proj.weight.shape
    st = [dict(m=torch.zeros(N, dtype=torch.float64, device=dev), absa=torch.zeros(N, dtype=torch.float64, device=dev),
               prof=[], x=[], n=0) for _ in range(n_layers)]
    if covariances:
        for s in st:
            s["Cin"] = torch.zeros(H, H, device=dev)
            s["Cout"] = torch.zeros(H, H, device=dev)
            s["mout"] = torch.zeros(H, dtype=torch.float64, device=dev)
    per_batch = max(1, sample // len(batches))
    per_batch_x = -(-inputs // len(batches))
    gen = torch.Generator().manual_seed(seed)
    pick = pick_x = None

    def hook(i):
        def f(mod, args, out):
            s = st[i]
            x = args[0].reshape(-1, H)
            a = neuron_acts(mod, x).float()
            s["m"] += a.sum(0, dtype=torch.float64)
            s["absa"] += a.abs().sum(0, dtype=torch.float64)
            s["prof"].append(a[pick].half().cpu())
            if inputs:
                s["x"].append(x[pick_x].half().cpu())
            s["n"] += x.shape[0]
            if covariances:
                xf, y = x.float(), out.reshape(-1, H).float()
                s["Cin"].addmm_(xf.T, xf)
                s["Cout"].addmm_(y.T, y)
                s["mout"] += y.sum(0, dtype=torch.float64)
        return f

    handles = [m.register_forward_hook(hook(i)) for i, m in enumerate(mlps)]
    for row in batches:
        length = row.shape[-1]
        pick = torch.randperm(length - 1, generator=gen)[:per_batch] + 1          # position 0 is BOS
        if inputs:
            pick_x = torch.randperm(length - 1, generator=gen)[:per_batch_x] + 1
        model_fwd(row)
    for h in handles:
        h.remove()

    out = []
    for i, s in enumerate(st):
        n = s["n"]
        dn = mlps[i].down_proj.weight.float().norm(dim=0)
        d = dict(m=(s["m"] / n).float().cpu(), dn=dn.cpu(), imp=((s["absa"] / n).float() * dn).cpu(),
                 prof=torch.cat(s["prof"]).T)                                       # neurons x samples
        if covariances:
            mu = (s["mout"] / n).float()
            d["Cin"] = (s["Cin"] / n).cpu()
            d["Cout"] = (s["Cout"] / n - torch.outer(mu, mu)).cpu()
        if inputs:
            d["x"] = torch.cat(s["x"])[:inputs]
        out.append(d)
        s.clear()
    return out


@torch.no_grad()
def fit_sketch_router(mlp, stats, rank):
    """Whitened low-rank estimate of all gate/up pre-activations:  [g; u] ~= Q (P x)."""
    dev = mlp.down_proj.weight.device
    N, H = mlp.gate_proj.weight.shape
    C = stats["Cin"].to(dev).clone()
    C += torch.eye(H, device=dev) * (C.diagonal().mean() * 1e-4)
    e, V = torch.linalg.eigh(C)
    e = e.clamp_min(e.max() * 1e-7)
    half, ihalf = (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T
    W = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight]).float()
    w = stats["dn"].to(dev).sqrt().repeat(2)[:, None]
    B = (W * w) @ half
    _, Ev = torch.linalg.eigh(B.T @ B)
    Vr = Ev[:, -min(rank, H):]                    # ascending: the most important directions come last
    P = Vr.T @ ihalf
    Q = W @ (half @ Vr)
    root = W @ half
    tv = root.pow(2).sum(1)                       # total variance of each pre-activation
    tc = (root[:N] * root[N:]).sum(1)             # covariance of a neuron's gate and up pre-activations
    return dict(P=P.cpu(), Q=Q.half().cpu(), tv=tv.cpu(), tc=tc.cpu(), m=stats["m"], dn=stats["dn"])


def kmeans(z, k, iters=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    cent = z[torch.randperm(len(z), generator=g)[:k].to(z.device)]
    for _ in range(iters):
        lab = torch.cdist(z, cent).argmin(1)
        cent = torch.stack([z[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
    return cent


def assign(x, lead, cent):
    """Cluster of every token: nearest centroid of the normalised leading sketch coordinates."""
    return torch.cdist(F.normalize(x @ lead.T, dim=1), cent).argmin(1)


@torch.no_grad()
def fit_mixture_router(mlp, x, router, k=8, rank=256, lead=32, inner=1024, shrink=256.0, seed=0, chunk=4096):
    """`k` local sketch routers, one per cluster of tokens (k-means on the leading sketch coordinates).

    x: a sample of this layer's FFN inputs (n x H); router: its global sketch (fit_sketch_router) of rank at
    least `inner`.  Each local fit is a reduced-rank regression from the `inner` most important global
    directions, shrunk towards the global router (weight `shrink`, in tokens).  Per token the cost equals
    that of a global router of the same rank plus the `lead` x H projection that picks the cluster.
    """
    dev = mlp.down_proj.weight.device
    N, H = mlp.gate_proj.weight.shape
    W = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight]).float()
    inner = min(inner, router["P"].shape[0])
    P0, Q0 = router["P"][-inner:].to(dev).float(), router["Q"][:, -inner:].to(dev).float()
    glob = (router["tv"].to(dev) - Q0[:, -rank:].pow(2).sum(1)).clamp_min(1e-12)      # residual of a rank-`rank` router
    glob_c = router["tc"].to(dev) - (Q0[:N, -rank:] * Q0[N:, -rank:]).sum(1)
    w = router["dn"].to(dev).sqrt().repeat(2)
    x = x.to(dev).float()
    Z = x @ P0.T
    cent = kmeans(F.normalize(Z[:, -lead:], dim=1), k, seed=seed)
    lab = assign(x, P0[-lead:], cent)
    eye = torch.eye(inner, device=dev)
    out = dict(P=[], Q=[], b=[], lm=[], v=[], c=[])
    rank = min(rank, inner)
    for j in range(k):
        xj, zj = x[lab == j], Z[lab == j]
        n = len(xj)
        if n < 8:                                              # empty cluster: fall back to the global router
            out["P"].append(P0[-rank:].cpu())
            out["Q"].append(Q0[:, -rank:].half().cpu())
            out["b"].append(torch.zeros(2 * N))
            out["lm"].append(torch.zeros(rank))
            out["v"].append(glob.cpu())
            out["c"].append(glob_c.cpu())
            continue
        zm, ym = zj.mean(0), xj.mean(0) @ W.T
        zc = zj - zm
        S = (zc.T @ zc + shrink * eye) / (n + shrink)          # sketch covariance inside the cluster
        K = torch.zeros(2 * N, inner, device=dev)
        for s0 in range(0, n, chunk):
            K += (xj[s0:s0 + chunk] @ W.T - ym).T @ zc[s0:s0 + chunk]
        K = (K + shrink * Q0) / (n + shrink)                   # cross-covariance of pre-activations and sketch
        e, V = torch.linalg.eigh(S)
        ihalf = (V * e.clamp_min(1e-6).rsqrt()) @ V.T
        A = K @ ihalf                                          # regression weights on whitened local coordinates
        _, Ev = torch.linalg.eigh((A * w[:, None]).T @ (A * w[:, None]))
        T = ihalf @ Ev[:, -rank:]                              # inner x rank: local coordinates from global ones
        Pj, Qj = T.T @ P0, A @ Ev[:, -rank:]                   # ascending: the most important come last
        second = torch.zeros(2 * N, device=dev)
        cross = torch.zeros(N, device=dev)
        for s0 in range(0, n, chunk):
            err = (xj[s0:s0 + chunk] @ W.T - ym) - (zc[s0:s0 + chunk] @ T) @ Qj.T
            second += err.pow(2).sum(0)
            cross += (err[:, :N] * err[:, N:]).sum(0)
        dof = n / max(n - rank, n / 2)                         # in-sample residuals are optimistic
        out["v"].append(((second * dof + shrink * glob) / (n + shrink)).cpu())
        out["c"].append(((cross * dof + shrink * glob_c) / (n + shrink)).cpu())
        out["P"].append(Pj.cpu())
        out["Q"].append(Qj.half().cpu())
        out["b"].append(ym.cpu())                              # y ~= b + Q (P x - lm)
        out["lm"].append((zm @ T).cpu())
    res = {key: torch.stack(val) for key, val in out.items()}
    return dict(res, lead=P0[-lead:].cpu(), cent=cent.cpu(), m=router["m"], dn=router["dn"], tc=router["tc"],
                tv=router["tv"])


@torch.no_grad()
def output_basis(stats, device, k):
    """Top-k principal directions of the layer's FFN output."""
    _, V = torch.linalg.eigh(stats["Cout"].to(device))
    return V[:, -min(k, V.shape[1]):].cpu()


# ---------------------------------------------------------------- block layout

def balanced_kmeans(X, k, size, iters=10, seed=0):
    """Spherical k-means with exact cluster sizes (largest-margin-first assignment)."""
    X = F.normalize(X, dim=1)
    g = torch.Generator().manual_seed(seed)
    cent = X[torch.randint(len(X), (1,), generator=g).item()][None]
    best = X @ cent[0]
    for _ in range(k - 1):                                    # farthest-point initialisation
        far = best.argmin()
        cent = torch.cat([cent, X[far][None]])
        best = torch.maximum(best, X @ X[far])
    for _ in range(iters):
        sim = X @ cent.T
        lab = torch.full((len(X),), -1, device=X.device)
        cap = torch.full((k,), size, device=X.device)
        rest = torch.arange(len(X), device=X.device)
        while len(rest):
            s = sim[rest].masked_fill(cap[None] == 0, -1e9)
            if (cap > 0).sum() == 1:
                lab[rest] = cap.argmax()
                break
            top = s.topk(2, 1)
            want, margin = top.indices[:, 0], top.values[:, 0] - top.values[:, 1]
            # accept, per cluster, the most certain candidates up to the remaining capacity
            order = margin.argsort(descending=True)
            key = want[order]
            stable = key.argsort(stable=True)                  # grouped by cluster, margin order kept
            grouped = order[stable]
            gkey = want[grouped]
            first = torch.searchsorted(gkey, torch.arange(k, device=X.device))
            rank = torch.arange(len(gkey), device=X.device) - first[gkey]
            take = rank < cap[gkey]
            lab[rest[grouped[take]]] = gkey[take]
            cap -= torch.bincount(gkey[take], minlength=k)
            rest = rest[lab[rest] < 0]
        cent = torch.zeros_like(cent).index_add_(0, lab, X)
        cent = F.normalize(cent, dim=1)
    return lab


@torch.no_grad()
def make_layout(stats, block_size, core_frac, device, iters=8, seed=0):
    """Neuron permutation: the `core` most important neurons first, then equal blocks of co-activating ones."""
    N = len(stats["m"])
    n_blocks = (N - int(core_frac * N)) // block_size
    n_core = N - n_blocks * block_size
    imp = stats["imp"].to(device)
    core = imp.topk(n_core).indices if n_core else torch.empty(0, dtype=torch.long, device=device)
    is_rest = torch.ones(N, dtype=torch.bool, device=device)
    is_rest[core] = False
    rest = is_rest.nonzero().squeeze(1)
    if block_size == 1:
        order = rest
    else:
        prof = stats["prof"].to(device).float()
        X = (prof - stats["m"].to(device)[:, None]).abs() * stats["dn"].to(device)[:, None]
        X = X[rest]
        X = X - X.mean(0)                        # remove the "everything is loud on this token" axis
        lab = balanced_kmeans(X, n_blocks, block_size, iters=iters, seed=seed)
        order = rest[lab.argsort(stable=True)]
    return dict(perm=torch.cat([core, order]).cpu(), n_core=n_core, n_blocks=n_blocks, block=block_size)


# ---------------------------------------------------------------- calibration, pass 2 (closed-form regressions)

def features(z):
    """[1, z, z^2 - 1] for whitened projections z."""
    return torch.cat([torch.ones_like(z[:, :1]), z, z * z - 1], 1)


@torch.no_grad()
def core_features(a, m, dn, core_idx, R, mu, sd):
    """Random projection of the (contribution-scaled) core activations: free features, the core runs anyway."""
    c = ((a[:, core_idx] - m[core_idx]) * dn[core_idx]) @ R
    return (c - mu) / sd


@torch.no_grad()
def fit_regressions(model_fwd, mlps, batches, layouts, routers, bases, energy_ranks=(256,), comp_rank=256,
                    comp_out=128, ridge=1e-3, delta=1e-8, core_dim=0, seed=0):
    """For every layer and layout name:
       energy[r]:  log block energy, or sqrt of the block's energy share,  ~  W_e^T features(P_r x)
                   (with core_dim > 0 also a variant that additionally sees the core activations)
       comp:       skipped block output in the top-`comp_out` output basis  ~  W_c (P_rc x)
    `layouts` is {name: [layout per layer]}."""
    n_layers = len(mlps)
    dev = mlps[0].down_proj.weight.device
    H = mlps[0].down_proj.weight.shape[0]
    cache = []
    for i, mlp in enumerate(mlps):
        U = bases[i][:, -comp_out:].to(dev)
        M = (U.T @ mlp.down_proj.weight.float())                      # comp_out x N
        c = dict(P={r: routers[i]["P"][-r:].to(dev) for r in set(energy_ranks) | ({comp_rank} if comp_rank else set())},
                 m=routers[i]["m"].to(dev), dn=routers[i]["dn"].to(dev), M={}, perm={})
        for name, lay in layouts.items():
            perm = lay[i]["perm"].to(dev)
            c["perm"][name] = perm
            c["M"][name] = M[:, perm[lay[i]["n_core"]:]].reshape(comp_out, lay[i]["n_blocks"], lay[i]["block"])
        c["core"] = {}
        for name, lay in layouts.items():
            nc = lay[i]["n_core"]
            if core_dim and nc:
                gen = torch.Generator().manual_seed(seed * 1000 + i)
                R = torch.randn(nc, core_dim, generator=gen).to(dev) / nc ** 0.5
                c["core"][name] = dict(idx=c["perm"][name][:nc], R=R, mu=None, sd=None)
        cache.append(c)

    acc = [dict(xtx={}, xty={}, ztz=0, ztc={}) for _ in range(n_layers)]

    def hook(i):
        def f(mod, args, out):
            c, s = cache[i], acc[i]
            x = args[0].reshape(-1, H)
            d = (neuron_acts(mod, x).float() - c["m"])
            xf = x.float()
            z = {r: xf @ P.T for r, P in c["P"].items()}
            phi = {r: features(z[r]) for r in energy_ranks}
            for r in energy_ranks:
                s["xtx"][r] = s["xtx"].get(r, 0) + phi[r].T @ phi[r]
            if comp_rank:
                zc = z[comp_rank]
                s["ztz"] = s["ztz"] + zc.T @ zc
            for name, lay in layouts.items():
                l = lay[i]
                dp = d[:, c["perm"][name][l["n_core"]:]].reshape(len(x), l["n_blocks"], l["block"])
                e = ((dp * c["dn"][c["perm"][name][l["n_core"]:]].reshape(l["n_blocks"], l["block"])) ** 2).sum(2)
                # two targets: log energy, and sqrt of the block's share (focuses the fit on the big blocks)
                ys = {"log": torch.log(e + delta), "share": (e / (e.sum(1, keepdim=True) + delta)).sqrt()}
                for r in energy_ranks:
                    for target, y in ys.items():
                        s["xty"][name, r, target] = s["xty"].get((name, r, target), 0) + phi[r].T @ y
                if name in c["core"]:
                    k = c["core"][name]
                    cf = ((d[:, k["idx"]] * c["dn"][k["idx"]]) @ k["R"])
                    if k["mu"] is None:                    # feature scale fixed from the first batch
                        k["mu"], k["sd"] = cf.mean(0), cf.std(0) + 1e-9
                    cf = (cf - k["mu"]) / k["sd"]
                    for r in energy_ranks:
                        ph = torch.cat([phi[r], cf], 1)
                        s["xtx"][name, r] = s["xtx"].get((name, r), 0) + ph.T @ ph
                        for target, y in ys.items():
                            key = (name, r, target, "core")
                            s["xty"][key] = s["xty"].get(key, 0) + ph.T @ y
                if comp_rank:
                    Y = torch.einsum("tbs,kbs->tbk", dp, c["M"][name])
                    s["ztc"][name] = s["ztc"].get(name, 0) + torch.einsum("tr,tbk->rbk", zc, Y)
        return f

    handles = [m.register_forward_hook(hook(i)) for i, m in enumerate(mlps)]
    for row in batches:
        model_fwd(row)
    for h in handles:
        h.remove()

    fits = [dict(energy={}, comp={}, core={}) for _ in range(n_layers)]

    def solve(A, B):
        A = A.double()
        A += torch.eye(len(A), device=A.device, dtype=A.dtype) * (A.diagonal().mean() * ridge)
        return torch.linalg.solve(A, B.double()).float()

    for i in range(n_layers):
        s = acc[i]
        for name in layouts:
            for r in energy_ranks:
                for target in ("log", "share"):
                    fits[i]["energy"][name, r, target] = solve(s["xtx"][r], s["xty"][name, r, target]).cpu()
                    if name in cache[i]["core"]:
                        fits[i]["energy"][name, r, target, "core"] = solve(s["xtx"][name, r], s["xty"][name, r, target, "core"]).cpu()
            if name in cache[i]["core"]:
                k = cache[i]["core"][name]
                fits[i]["core"][name] = dict(R=k["R"].cpu(), mu=k["mu"].cpu(), sd=k["sd"].cpu())
            if comp_rank:
                rbk = s["ztc"][name]
                r, b, k = rbk.shape
                fits[i]["comp"][name] = solve(s["ztz"], rbk.reshape(r, b * k)).reshape(r, b, k).permute(1, 0, 2).half().cpu()
        acc[i] = None
    return fits


# ---------------------------------------------------------------- simulated sparse forward

def quantize_columns(W, bits):
    """Low-bit copy of a down projection (H x N), one scale per neuron (column)."""
    if bits == 1:
        return W.sign() * W.abs().mean(0)
    if bits == 2:                                       # four levels, step chosen for bell-shaped weights
        step = 0.9957 * W.std(0).clamp_min(1e-12)
        return ((W / step).floor().clamp(-2, 1) + 0.5) * step
    top = 2 ** (bits - 1) - 1
    step = W.abs().amax(0).clamp_min(1e-12) / top
    return (W / step).round() * step


def quantize_columns_int8(W, bits):
    """Compact low-bit copy of a down projection (H x N): (q: int8 [H, N], scale: float32 [N]).
    `q.float() * scale` equals `quantize_columns(W, bits)` while using 4x less memory."""
    if bits == 1:
        return W.sign().to(torch.int8), W.abs().mean(0).float()
    if bits == 2:                                       # exact integers in {-3, -1, 1, 3}
        step = 0.9957 * W.std(0).clamp_min(1e-12)
        q = (2 * (W / step).floor().clamp(-2, 1) + 1).to(torch.int8)
        return q, (0.5 * step).float()
    top = 2 ** (bits - 1) - 1
    step = W.abs().amax(0).clamp_min(1e-12) / top
    q = (W / step).round().clamp(-top, top).to(torch.int8)
    return q, step.float()


class BlockPatch:
    """Context manager replacing FFN forwards with the block-sparse computation.

    router: 'oracle' (true activations, upper bound) | 'sketch' (rank `rank`) | 'mixture' (local sketches of
            fit_mixture_router) | 'upfirst' (exact `up` for every neuron, only the gate is estimated -- from a
            sketch or local routers) | 'energy' (rank `rank`)
    score:  how the sketch estimate is turned into a neuron's importance: 'bayes' (expected squared
            contribution given the router's residual variance) or 'plain' (plug-in + `unc` bonus)
    cascade: for single-neuron blocks, share of extra candidates whose gate is computed exactly
    comp:   'none' | 'tail' (needs router='sketch') | 'linear'
    frac:   fraction of blocks computed (float or per-layer list); eps: per-token adaptive budget instead
    beta:   importance = |d|^2 (Var(a) + beta (E[a] - m)^2) for the 'bayes' score.  1 is E[(a - m)^2], right
            when skipped neurons are filled with their mean; with the posterior-mean 'tail' fill only the
            uncertainty is lost, and about 0.25 works better
    chunk:  at most this many tokens are routed at once
    """

    def __init__(self, mlps, layout, routers, bases=None, fits=None, name=None, router="sketch", rank=1024,
                 comp="none", frac=0.5, eps=None, unc=0.3, tail=1024, comp_rank=256, comp_out=128, only=None,
                 target="log", core=False, score="bayes", cascade=0.0, chunk=4096, beta=1.0):
        self.mlps, self.layout, self.routers, self.bases, self.fits, self.name = mlps, layout, routers, bases, fits, name
        self.score_kind, self.cascade = score, cascade
        self.router, self.rank, self.comp, self.frac, self.eps, self.unc = router, rank, comp, frac, eps, unc
        self.tail, self.comp_rank, self.comp_out, self.only, self.target = tail, comp_rank, comp_out, only, target
        self.core = core
        self.chunk = chunk                                # longer inputs are processed in pieces (router memory)
        self.beta = beta
        self.used = []                                    # per call: fraction of neurons computed

    def __enter__(self):
        for i, mlp in enumerate(self.mlps):
            if self.only is None or i in self.only:
                mlp.forward = self._make(i, mlp)
        return self

    def __exit__(self, *exc):
        for mlp in self.mlps:
            mlp.__dict__.pop("forward", None)

    def _make(self, i, mlp):
        dev = mlp.down_proj.weight.device
        w_dtype = mlp.down_proj.weight.dtype
        lay, r = self.layout[i], self.routers[i]
        perm = lay["perm"].to(dev)
        nb, bs, nc = lay["n_blocks"], lay["block"], lay["n_core"]
        N, H = mlp.gate_proj.weight.shape
        m, dn = r["m"].to(dev), r["dn"].to(dev)
        frac = self.frac[i] if isinstance(self.frac, list) else self.frac
        eps = self.eps[i] if isinstance(self.eps, list) else self.eps
        k_blocks = max(0, min(nb, round(frac * nb)))
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(N, device=dev)
        P = Q = vg = vu = cgu = W_e = W_c = U = DtU = mix = gate = None
        if self.router == "upfirst":                              # only the gate is estimated: rows 0..N-1
            if "cent" in r:                                       # local routers
                gate = {k: r[k].to(dev) for k in ("lead", "cent")}
                keep = min(self.rank, r["P"].shape[1])
                gate["P"] = r["P"][:, -keep:].to(device=dev, dtype=w_dtype)
                gate["Q"] = r["Q"][:, :N, -keep:].to(dev)
                gate["lm"], gate["b"] = r["lm"][:, -keep:].to(dev), r["b"][:, :N].to(dev)
                gate["v"] = r["v"][:, :N].to(dev)
                if keep < r["P"].shape[1]:
                    gate["v"] = gate["v"] + r["Q"][:, :N, :-keep].to(dev).float().pow(2).sum(2)
            else:                                                 # one basis
                gate = dict(P=r["P"][-self.rank:].to(dev), Q=r["Q"][:N, -self.rank:].to(dev).float())
                gate["v"] = (r["tv"][:N].to(dev) - gate["Q"].pow(2).sum(1)).clamp_min(1e-12)
        if self.router in ("sketch", "energy"):
            P = r["P"][-self.rank:].to(dev)
        if self.router == "mixture":
            mix = {k: r[k].to(dev) for k in ("lead", "cent", "b", "v", "c")}
            keep = min(self.rank, r["P"].shape[1])                # truncated to the most important directions
            mix["P"] = r["P"][:, -keep:].to(device=dev, dtype=w_dtype)
            mix["Q"] = r["Q"][:, :, -keep:].to(dev)               # Q stays in fp16
            mix["lm"] = r["lm"][:, -keep:].to(dev)
            if keep < r["P"].shape[1]:                            # what was cut off becomes residual variance
                cut = r["Q"][:, :, :-keep].to(dev).float()
                mix["v"] = mix["v"] + cut.pow(2).sum(2)
                mix["c"] = mix["c"] + (cut[:, :N] * cut[:, N:]).sum(2)
        if self.router == "sketch":
            Q = r["Q"][:, -self.rank:].to(dev).float()
            rv = (r["tv"].to(dev) - (Q * Q).sum(1)).clamp_min(0)
            vg, vu = rv[:N], rv[N:]
            cgu = r["tc"].to(dev) - (Q[:N] * Q[N:]).sum(1) if "tc" in r else torch.zeros_like(vg)
        core = None
        if self.router == "energy":
            key = (self.name, self.rank, self.target) + (("core",) if self.core else ())
            W_e = self.fits[i]["energy"][key].to(dev)
            if self.core:
                core = {k: v.to(dev) for k, v in self.fits[i]["core"][self.name].items()}
                core_idx = perm[:nc]
        if self.comp == "linear":
            U = self.bases[i][:, -self.comp_out:].to(dev)
            W_c = self.fits[i]["comp"][self.name].to(dev).float()          # blocks x rank x out
            Pc = r["P"][-self.comp_rank:].to(dev)
        if self.comp == "tail":
            U = self.bases[i][:, -self.tail:].to(device=dev, dtype=w_dtype)
            DtU = (mlp.down_proj.weight.float().T @ U.float()).to(w_dtype)  # N x tail
        DQ_q = DQ_scale = None
        if self.comp.startswith("int"):                  # skipped (or all) neurons through a low-bit copy of down
            DQ_q, DQ_scale = quantize_columns_int8(mlp.down_proj.weight.data.float(), int(self.comp[3]))

        def fwd(x):
            shape = x.shape
            x2 = x.reshape(-1, H)
            T = len(x2)
            if self.chunk and T > self.chunk:
                return torch.cat([fwd(part) for part in x2.split(self.chunk)]).reshape(shape)
            a = neuron_acts(mlp, x2)
            ahat = None
            tvg, tvu, tcg = vg, vu, cgu                           # residual (co)variances of this call
            uex = None
            if self.router == "oracle":
                e = ((a.float() - m) * dn) ** 2
                score = e[:, perm[nc:]].reshape(T, nb, bs).sum(2)
            elif self.router == "upfirst":                        # exact up everywhere, the gate from a sketch
                uex = mlp.up_proj(x2).float()
                xf = x2.float()
                if "cent" in gate:
                    lab = assign(xf, gate["lead"], gate["cent"])
                    g = torch.empty(T, N, device=dev)
                    for j in lab.unique().tolist():
                        t = lab == j
                        g[t] = (xf[t] @ gate["P"][j].float().T - gate["lm"][j]) @ gate["Q"][j].float().T + gate["b"][j]
                    tvg = gate["v"][lab]
                else:
                    g = (xf @ gate["P"].T) @ gate["Q"].T
                    tvg = gate["v"]
                act, sd = activation(mlp), tvg.clamp_min(0).sqrt()
                m1 = m2 = 0
                for node, weight in _QUAD:                        # E[act(g')] and E[act(g')^2]
                    sg = act(g + sd * node)
                    m1, m2 = m1 + weight * sg, m2 + weight * sg * sg
                ahat = m1 * uex
                e = ((m2 - m1 * m1).clamp_min(0) * uex * uex + self.beta * (ahat - m) ** 2) * dn ** 2
                score = e[:, perm[nc:]].reshape(T, nb, bs).sum(2)
            elif self.router in ("sketch", "mixture"):
                if self.router == "sketch":
                    y = (x2.float() @ P.T) @ Q.T
                else:                                             # the local router of every token's cluster
                    xf = x2.float()
                    lab = assign(xf, mix["lead"], mix["cent"])
                    y = torch.empty(T, 2 * N, device=dev)
                    for j in lab.unique().tolist():
                        t = lab == j
                        y[t] = (xf[t] @ mix["P"][j].float().T - mix["lm"][j]) @ mix["Q"][j].float().T + mix["b"][j]
                    tvg, tvu, tcg = mix["v"][lab, :N], mix["v"][lab, N:], mix["c"][lab]
                g, u = y[:, :N], y[:, N:]
                if self.score_kind == "bayes":
                    ahat, e = posterior(activation(mlp), g, u, tvg, tvu, tcg, m)
                    if self.beta != 1:
                        e = (e - (1 - self.beta) * (ahat - m) ** 2).clamp_min(0)
                else:
                    sg = activation(mlp)(g)
                    ahat = sg * u
                    e = (ahat - m) ** 2 + self.unc * (sg ** 2 * tvu + u ** 2 * tvg + tvg * tvu)
                e = e * dn ** 2
                score = e[:, perm[nc:]].reshape(T, nb, bs).sum(2)
            else:
                phi = features(x2.float() @ P.T)
                if core is not None:
                    cf = core_features(a.float(), m, dn, core_idx, core["R"], core["mu"], core["sd"])
                    phi = torch.cat([phi, cf], 1)
                score = phi @ W_e                                           # predicted block importance
            chosen = torch.zeros(T, nb, dtype=torch.bool, device=dev)
            if eps is not None:
                if eps <= 0:
                    chosen[:] = True
                else:
                    if self.router != "energy":
                        en = score
                    else:
                        en = score.exp() if self.target == "log" else score.clamp_min(0) ** 2
                    top, idx = en.sort(1, descending=True)         # smallest set covering 1 - eps
                    have = torch.cat([torch.zeros_like(top[:, :1]), top.cumsum(1)[:, :-1]], 1)
                    chosen.scatter_(1, idx, have < (1 - eps) * en.sum(1, keepdim=True))
            elif k_blocks:
                chosen.scatter_(1, score.topk(k_blocks, 1).indices, True)
            if self.cascade and self.router in ("sketch", "mixture", "upfirst") and bs == 1 and chosen.any():
                # second look: exact gate for the best (budget + margin) neurons, then choose among them
                k_t = chosen.sum(1, keepdim=True)                      # budget per token
                margin = round(self.cascade * N)
                cand = score.topk(min(nb, int(k_t.max()) + margin), 1).indices
                n_i = perm[nc:][cand]                                  # block position -> neuron
                gx = mlp.gate_proj(x2).float().gather(1, n_i)
                sg = activation(mlp)(gx)
                if self.router == "upfirst":                           # gate and up known: exact activations
                    mu, cond = uex.gather(1, n_i), 0.0
                else:
                    cvg, cvu, ccg = (v.expand(T, N).gather(1, n_i) for v in (tvg, tvu, tcg))
                    rho = correlation(cvg, cvu, ccg)
                    t = ((gx - g.gather(1, n_i)) / cvg.sqrt().clamp_min(1e-6)).clamp(-4, 4)  # standardised residual
                    mu = u.gather(1, n_i) + rho * cvu.sqrt() * t
                    cond = cvu * (1 - rho * rho)
                e2 = (sg * sg * cond + self.beta * (sg * mu - m[n_i]) ** 2) * dn[n_i] ** 2
                place = torch.arange(cand.shape[1], device=dev)
                e2 = torch.where(place < k_t + margin, e2, -1.0)        # only this token's own candidates
                rank = e2.argsort(1, descending=True).argsort(1)
                chosen = torch.zeros_like(chosen).scatter_(1, cand, rank < k_t)
                ahat = ahat.scatter(1, n_i, sg * mu)
            keep_perm = torch.cat([torch.ones(T, nc, dtype=torch.bool, device=dev),
                                   chosen.repeat_interleave(bs, 1)], 1)
            keep = keep_perm[:, inv]
            self.used.append(keep_perm.float().mean().item())
            out = mlp.down_proj(torch.where(keep, a, m.to(a.dtype)))
            if DQ_q is not None:
                vec = (torch.where(keep, a.float(), ahat) - m) if self.comp.endswith("all") else torch.where(keep, 0.0, ahat - m)
                if out.dtype in (torch.bfloat16, torch.float16):
                    # {-3,-1,1,3} (2-bit), {-1,0,1} (1-bit) and {-7..7} (4-bit) are exact in BF16/FP16
                    fill_out = (vec * DQ_scale).to(out.dtype) @ DQ_q.to(out.dtype).T
                else:
                    fill_out = ((vec * DQ_scale) @ DQ_q.float().T).to(out.dtype)
                if self.comp.endswith("all"):             # down of every neuron from the low-bit copy
                    out = mlp.down_proj(m.to(a.dtype).expand_as(a)) + fill_out
                else:
                    out = out + fill_out
            elif self.comp == "tail":
                rest = torch.where(keep, 0.0, ahat - m)
                out = out + ((rest.to(DtU.dtype) @ DtU) @ U.T).to(out.dtype)
            elif self.comp == "linear":
                zc = x2.float() @ Pc.T
                c = torch.einsum("tr,brk->tbk", zc, W_c)
                c = (c * (~chosen)[..., None]).sum(1)
                out = out + (c @ U.T).to(out.dtype)
            return out.reshape(shape)

        return fwd

    def cost(self, H, N, used=None):
        """Multiply-adds of a sparse runtime relative to the dense FFN (router + active neurons + compensation)."""
        used = sum(self.used) / len(self.used) if used is None else used
        lay = self.layout[0]
        nb, bs = lay["n_blocks"], lay["block"]
        skipped = (1 - used) * N
        c = used * N * 3 * H
        if self.router == "upfirst":                          # up for all, gate and down for the chosen ones
            r0 = self.routers[0]
            c = N * H + used * N * 2 * H + min(self.cascade, 1 - used) * N * H + self.rank * H + N * self.rank
            if "cent" in r0:
                c += r0["lead"].shape[0] * H
        if self.router in ("sketch", "mixture"):
            c += self.rank * H + 2 * N * self.rank + min(self.cascade, 1 - used) * N * H     # gate rows of rejected candidates
            if self.router == "mixture":
                c += self.routers[0]["lead"].shape[0] * H                                    # picks the cluster
        elif self.router == "energy":
            c += self.rank * H + (2 * self.rank + 1) * nb
            if self.core:
                dim = self.fits[0]["core"][self.name]["R"].shape[1]
                c += lay["n_core"] * dim + dim * nb
        if self.comp == "tail":
            c += skipped * self.tail + self.tail * H
        elif self.comp == "linear":
            shared = self.router in ("sketch", "energy") and self.rank >= self.comp_rank
            c += (0 if shared else self.comp_rank * H) + skipped / bs * self.comp_rank * self.comp_out + self.comp_out * H
        elif self.comp.startswith("int"):
            c += skipped * H                                  # multiply-adds with low-bit weights
        return c / (3 * N * H)

    def traffic(self, used=None, down_bits=16):
        """Up-first with int8 gate and up: bytes of FFN weights read per token relative to the dense int8 FFN
        (the chosen columns of down are read in `down_bits`, the rest through the low-bit fill)."""
        used = sum(self.used) / len(self.used) if used is None else used
        fill = int(self.comp[3]) if self.comp.startswith("int") else 0
        up, gate = 1, used + min(self.cascade, 1 - used)
        return (up + gate + used * down_bits / 8 + (1 - used) * fill / 8) / 3
