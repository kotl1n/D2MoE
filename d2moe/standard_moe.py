"""D2MoE -> Standard Native MoE converter targeting unmodified llama.cpp / LM Studio / Ollama / Strata.

Implements exact `llama.cpp` `afmoe` MoE inference semantics:
    logits = x @ W_router.T                         # (T, E)
    probs  = sigmoid(logits)                        # (T, E)
    sel    = topk(probs + exp_probs_b, k).indices   # (T, k)
    w      = probs.gather(-1, sel) * route_scale    # route_norm = False
    y_moe  = sum_{e in sel} w_e * D_e(silu(G_e x) * (U_e x))
    y_sh   = D_sh(silu(G_sh x) * (U_sh x))
    y      = y_moe + y_sh

Three progressive quality stages (all logged & comparable on disjoint EN/RU/code KL + real tasks):
  - Stage 4A: Partitioning (top energy core -> shared_expert, balanced spherical k-means -> E experts)
              + closed-form Ridge router + sequential closed-form Ridge refit of (D_sh, D_exps).
  - Stage 4B: Layer-wise alternating AdamW router optimization (straight-through top-k sigmoid gating
              minimizing ||Y_dense - Y_afmoe||^2 + energy-ranking loss) + Ridge refit of (D_sh, D_exps).
  - Stage 4C: End-to-end KL distillation polish (optional; frozen attn/emb/lm_head, trains routers + D).
"""
from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn.functional as F

from .blocks import balanced_kmeans


def _expert_outputs_all(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    core_idx: torch.Tensor,
    exp_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact dense activations & per-expert output norms (memory-efficient chunked)."""
    # x: (T, H)
    g = x @ gate_w.T
    u = x @ up_w.T
    a = F.silu(g) * u  # (T, N)
    a_core = a[:, core_idx]
    E, d_exp = exp_idx.shape
    a_exp = a[:, exp_idx.reshape(-1)].view(x.shape[0], E, d_exp)
    # y_sh = a_core @ D_core.T
    y_sh = a_core @ down_w[:, core_idx].T
    # expert output norms ||D_e a_e||_2 for router supervision
    norms = torch.empty((x.shape[0], E), device=x.device, dtype=torch.float32)
    for e in range(E):
        ie = exp_idx[e]
        ye = a_exp[:, e, :] @ down_w[:, ie].T
        norms[:, e] = ye.float().norm(dim=-1)
    return a_core, a_exp, y_sh, norms


def afmoe_forward_layer(
    x: torch.Tensor,
    gate_sh: torch.Tensor,
    up_sh: torch.Tensor,
    down_sh: torch.Tensor,
    gate_exps: torch.Tensor,
    up_exps: torch.Tensor,
    down_exps: torch.Tensor,
    W_router: torch.Tensor,
    exp_probs_b: torch.Tensor,
    k: int,
    route_scale: float = 1.0,
) -> torch.Tensor:
    """Exact `llama.cpp` `afmoe` MoE layer forward (matches src/models/afmoe.cpp bit-for-bit)."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    T, H = x2.shape
    E, d_exp, _ = gate_exps.shape

    # Shared expert (always on)
    a_sh = F.silu(x2 @ gate_sh.T) * (x2 @ up_sh.T)
    y = (a_sh @ down_sh.T).float()

    # Sigmoid routing with selection bias (route_norm=False)
    logits = (x2.float() @ W_router.float().T)
    probs = torch.sigmoid(logits)
    sel = (probs + exp_probs_b.float()).topk(k, dim=-1).indices  # (T, k)
    wts = probs.gather(-1, sel) * float(route_scale)

    # Accumulate selected routed experts (grouped by expert id for GPU speed)
    for e in range(E):
        mask = sel == e
        if not mask.any():
            continue
        ti, ki = mask.nonzero(as_tuple=True)
        xe = x2[ti]
        ae = F.silu(xe @ gate_exps[e].T) * (xe @ up_exps[e].T)
        ye = (ae @ down_exps[e].T).float()
        y.index_add_(0, ti, ye * wts[ti, ki, None].to(ye.dtype))

    return y.to(x.dtype).reshape(orig_shape)


@torch.no_grad()
def partition_layer(
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    X_calib: torch.Tensor,
    d_exp: int,
    n_shared: int,
    n_experts: int,
    sample_tokens: int = 4096,
    kmeans_iters: int = 12,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition N neurons into `core_idx` (shared_expert) and `exp_idx` (E, d_exp)."""
    dev = down_w.device
    N = gate_w.shape[0]
    n_core = n_shared * d_exp
    assert n_core + n_experts * d_exp == N, f"{n_core} + {n_experts}*{d_exp} != {N}"

    T = X_calib.shape[0]
    # Compute mean, energy E[(a - m)^2] * ||d||^2, and sampled activation profiles
    m = torch.zeros(N, device=dev, dtype=torch.float64)
    sq = torch.zeros(N, device=dev, dtype=torch.float64)
    chunk = 1024
    for t0 in range(0, T, chunk):
        xc = X_calib[t0 : t0 + chunk].to(dev, dtype=gate_w.dtype)
        ac = (F.silu(xc @ gate_w.T) * (xc @ up_w.T)).double()
        m += ac.sum(0)
        sq += ac.pow(2).sum(0)
    m = (m / T).float()
    var = (sq / T - m.double().pow(2)).clamp_min(0.0).float()
    dn = down_w.float().norm(dim=0)
    energy = var * dn.pow(2)

    core_idx = energy.topk(n_core).indices.sort().values
    is_core = torch.zeros(N, dtype=torch.bool, device=dev)
    is_core[core_idx] = True
    rest = (~is_core).nonzero(as_tuple=False).squeeze(1)

    # Sample profiles for spherical balanced k-means
    gen = torch.Generator().manual_seed(seed)
    n_samp = min(sample_tokens, T)
    pick = torch.randperm(T, generator=gen)[:n_samp]
    xs = X_calib[pick].to(dev, dtype=gate_w.dtype)
    # Chunk to avoid large temp tensor
    prof_parts = []
    for t0 in range(0, n_samp, 512):
        xc = xs[t0 : t0 + 512]
        ac = (F.silu(xc @ gate_w.T) * (xc @ up_w.T)).float()
        prof_parts.append(ac[:, rest])
    prof = torch.cat(prof_parts, dim=0).T  # (n_rest, n_samp)
    prof = (prof - m[rest, None]).abs() * dn[rest, None]
    prof = prof - prof.mean(dim=0, keepdim=True)
    lab = balanced_kmeans(prof, n_experts, d_exp, iters=kmeans_iters, seed=seed)
    order = lab.argsort(stable=True)
    exp_idx = rest[order].view(n_experts, d_exp)
    # Sort each expert's neuron indices for cleaner memory access
    exp_idx = exp_idx.sort(dim=1).values
    return core_idx, exp_idx


@torch.no_grad()
def fit_ridge_router(
    X: torch.Tensor,
    target_scores: torch.Tensor,
    lam: float = 1e-2,
    gain: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form Ridge router predicting expert output energy ||Y_e(x)||_2, scaled for sharp sigmoid."""
    dev = target_scores.device
    Xf = X.to(dev, dtype=torch.float32)
    T, H = Xf.shape
    # Center targets so relative expert ranking is captured cleanly by linear projection
    mu_y = target_scores.mean(dim=0, keepdim=True)
    sd_y = target_scores.std(dim=0, keepdim=True).clamp_min(1e-6)
    Yn = (target_scores - mu_y) / sd_y  # (T, E)
    # Ridge normal eq: (X^T X + lam * trace/H * I) W^T = X^T Yn
    XtX = Xf.T @ Xf
    reg = lam * (XtX.diagonal().mean().clamp_min(1e-6))
    XtX.diagonal().add_(reg)
    XtY = Xf.T @ Yn
    W_T = torch.linalg.solve(XtX, XtY)  # (H, E)
    W_router = (W_T.T * gain).contiguous()  # (E, H)
    # Selection bias proportional to mean expert energy so always-helpful experts break ties
    b_sel = ((mu_y.squeeze(0) - mu_y.mean()) / mu_y.std().clamp_min(1e-6) * 0.05).contiguous()
    return W_router, b_sel


@torch.no_grad()
def compute_sparse_acts_and_weights(
    X: torch.Tensor,
    gate_sh: torch.Tensor,
    up_sh: torch.Tensor,
    gate_exps: torch.Tensor,
    up_exps: torch.Tensor,
    W_router: torch.Tensor,
    exp_probs_b: torch.Tensor,
    k: int,
    route_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return weighted sparse activation matrix A_act (T, N_perm) where column order is [core, exp_0, ..., exp_{E-1}]."""
    dev = gate_sh.device
    T = X.shape[0]
    E, d_exp, _ = gate_exps.shape
    n_core = gate_sh.shape[0]
    N = n_core + E * d_exp
    # Build XtX/A_act incrementally by caller if T is large; here compute on chunk
    Xf = X.to(dev, dtype=gate_sh.dtype)
    A = torch.zeros((T, N), device=dev, dtype=torch.float32)
    A[:, :n_core] = (F.silu(Xf @ gate_sh.T) * (Xf @ up_sh.T)).float()

    logits = Xf.float() @ W_router.float().T
    probs = torch.sigmoid(logits)
    sel = (probs + exp_probs_b.float()).topk(k, dim=-1).indices
    wts = probs.gather(-1, sel) * float(route_scale)

    for e in range(E):
        mask = sel == e
        if not mask.any():
            continue
        ti, ki = mask.nonzero(as_tuple=True)
        xe = Xf[ti]
        ae = (F.silu(xe @ gate_exps[e].T) * (xe @ up_exps[e].T)).float()
        c0 = n_core + e * d_exp
        A[ti, c0 : c0 + d_exp] = ae * wts[ti, ki, None]
    return A, probs


@torch.no_grad()
def ridge_refit_down(
    X_in: torch.Tensor,
    Y_tgt: torch.Tensor,
    gate_sh: torch.Tensor,
    up_sh: torch.Tensor,
    down_sh_orig: torch.Tensor,
    gate_exps: torch.Tensor,
    up_exps: torch.Tensor,
    down_exps_orig: torch.Tensor,
    W_router: torch.Tensor,
    exp_probs_b: torch.Tensor,
    k: int,
    route_scale: float = 1.0,
    lam_rel: float = 1e-3,
    chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Exact closed-form Ridge refit of [D_sh, D_exps] shrinking toward original dense columns:
        D_new = (Y^T A + lam * D_orig) (A^T A + lam * I)^{-1}
    Returns (down_sh_new, down_exps_new, mse_before, mse_after).
    """
    dev = down_sh_orig.device
    E, d_exp, _ = gate_exps.shape
    H = down_sh_orig.shape[0]
    n_core = down_sh_orig.shape[1]
    N = n_core + E * d_exp
    T = X_in.shape[0]

    D_orig = torch.cat([down_sh_orig.float(), down_exps_orig.permute(1, 0, 2).reshape(H, E * d_exp).float()], dim=1)
    G = torch.zeros((N, N), device=dev, dtype=torch.float32)
    B = torch.zeros((H, N), device=dev, dtype=torch.float32)
    se_before = 0.0
    y_energy = 0.0

    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        xc = X_in[t0:t1].to(dev)
        yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
        ac, _ = compute_sparse_acts_and_weights(
            xc, gate_sh, up_sh, gate_exps, up_exps, W_router, exp_probs_b, k, route_scale
        )
        G.addmm_(ac.T, ac)
        B.addmm_(yc.T, ac)
        pred_old = ac @ D_orig.T
        se_before += (yc - pred_old).pow(2).sum().item()
        y_energy += yc.pow(2).sum().item()

    diag_mean = G.diagonal().mean().clamp_min(1e-6)
    lam = lam_rel * diag_mean
    # Solve (G + lam I) D_new^T = (B + lam D_orig)^T via Cholesky (super fast on Blackwell!)
    G.diagonal().add_(lam)
    rhs = (B + lam * D_orig).T  # (N, H)
    L = torch.linalg.cholesky(G)
    D_new = torch.cholesky_solve(rhs, L).T  # (H, N)

    se_after = 0.0
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        xc = X_in[t0:t1].to(dev)
        yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
        ac, _ = compute_sparse_acts_and_weights(
            xc, gate_sh, up_sh, gate_exps, up_exps, W_router, exp_probs_b, k, route_scale
        )
        pred_new = ac @ D_new.T
        se_after += (yc - pred_new).pow(2).sum().item()

    rel_before = se_before / max(y_energy, 1e-12)
    rel_after = se_after / max(y_energy, 1e-12)
    d_sh_new = D_new[:, :n_core].to(down_sh_orig.dtype).contiguous()
    d_exps_new = D_new[:, n_core:].view(H, E, d_exp).permute(1, 0, 2).to(down_exps_orig.dtype).contiguous()
    return d_sh_new, d_exps_new, rel_before, rel_after


def optimize_router_ste(
    X_in: torch.Tensor,
    Y_tgt: torch.Tensor,
    Y_sh: torch.Tensor,
    Y_exps: torch.Tensor,  # (T, E, H) precomputed expert outputs on GPU/CPU? Keep low-mem via chunking!
    W_router_init: torch.Tensor,
    b_sel_init: torch.Tensor,
    k: int,
    route_scale: float = 1.0,
    steps: int = 200,
    batch_size: int = 1024,
    lr: float = 2e-3,
    aux_rank_w: float = 0.05,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimize (W_router, b_sel) using straight-through top-k sigmoid gating on precomputed expert outputs!

    Y_exps shape: (T, E, H) in fp16 on CPU or GPU (for T=8192, E=64, H=6656 it's 7 GB -> fits easily on 96 GB GPU!).
    Actually even better: passes exact per-token expert residual target `R = Y_tgt - Y_sh`.
    """
    dev = W_router_init.device
    W_r = torch.nn.Parameter(W_router_init.float().clone())
    b_s = torch.nn.Parameter(b_sel_init.float().clone())
    opt = torch.optim.AdamW([W_r, b_s], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    T, E, H = Y_exps.shape
    R_tgt = (Y_tgt.float() - Y_sh.float())  # (T, H)
    # Precompute expert output norms for ranking auxiliary loss
    e_norms = None
    if aux_rank_w > 0:
        e_norms = torch.empty((T, E), device=dev, dtype=torch.float32)
        for t0 in range(0, T, 512):
            e_norms[t0 : t0 + 512] = Y_exps[t0 : t0 + 512].to(dev, dtype=torch.float32).norm(dim=-1)
        e_norms = e_norms / e_norms.mean(dim=-1, keepdim=True).clamp_min(1e-6)

    g = torch.Generator(device="cpu").manual_seed(seed)
    for step in range(steps):
        idx = torch.randint(0, T, (min(batch_size, T),), generator=g)
        xb = X_in[idx].to(dev, dtype=torch.float32)
        rb = R_tgt[idx].to(dev, dtype=torch.float32)
        yb = Y_exps[idx].to(dev, dtype=torch.float32)  # (B, E, H)

        logits = xb @ W_r.T
        probs = torch.sigmoid(logits)
        # Straight-through top-k selection mask
        with torch.no_grad():
            sel = (probs + b_s).topk(k, dim=-1).indices
            mask = torch.zeros_like(probs)
            mask.scatter_(1, sel, 1.0)
        # Forward uses exact hard top-k probs (matches llama.cpp!); backward flows through probs
        w_hard = probs * mask * float(route_scale)
        # Add soft-gate straight-through gradient for unselected borderline experts
        p_soft = probs * float(route_scale)
        w_st = w_hard + (p_soft - p_soft.detach()) * 0.05

        pred = torch.einsum("be,beh->bh", w_st, yb)
        loss_mse = (pred - rb).pow(2).sum(dim=-1).mean() / rb.pow(2).sum(dim=-1).mean().clamp_min(1e-6)
        loss = loss_mse
        if aux_rank_w > 0 and e_norms is not None:
            nb = e_norms[idx]
            # Soft binary supervision: push router logits higher on higher-energy experts
            loss_aux = F.mse_loss(probs, (nb / nb.max(dim=-1, keepdim=True).values.clamp_min(1e-6)).clamp(0.0, 1.0))
            loss = loss + aux_rank_w * loss_aux

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    return W_r.detach().contiguous(), b_s.detach().contiguous()


@torch.no_grad()
def convert_model_to_afmoe(
    model,
    calib_batches: list[torch.Tensor],
    d_exp: int = 256,
    n_shared: int = 14,
    n_experts: int = 64,
    k: int = 24,
    num_dense_layers: int = 2,
    route_scale: float = 1.0,
    router_steps: int = 200,
    do_ridge_d: bool = True,
    max_calib_tokens: int = 12288,
    device: str = "cuda",
) -> dict[str, Any]:
    """Convert Muse-Glimmer `model` sequentially layer-by-layer into standard `afmoe` MoE params.

    Returns dict with per-layer converted weights (CPU bf16/fp32 to keep VRAM low) + ablation log.
    """
    t0 = time.time()
    lm = model.model.language_model
    layers = lm.layers
    L = len(layers)
    H = model.config.text_config.hidden_size
    N = model.config.text_config.intermediate_size

    # Step 1: Collect exact dense FFN inputs & outputs on calib batches
    print(f"[afmoe-conv] Collecting dense activations (L={L}, dense_lead={num_dense_layers}, d_exp={d_exp}, S={n_shared}, E={n_experts}, k={k}, steps={router_steps}, ridge_d={do_ridge_d})", flush=True)
    # Propagate hidden states through the model using hooks on layer 0 input, then layer-by-layer!
    # Keep `h_dense` and `h_moe` in CPU fp16 (12288 * 6656 * 2B = 163 MB — tiny!)
    x_buf = []
    n_seen = 0
    for row in calib_batches:
        if n_seen >= max_calib_tokens:
            break
        take = min(row.shape[-1], max_calib_tokens - n_seen)
        x_buf.append(row[:take].clone())
        n_seen += take

    # Store per-layer converted dicts on CPU
    moe_layers: dict[int, dict[str, torch.Tensor]] = {}
    layer_logs: list[dict[str, Any]] = []

    # Hook to capture exact post-attn/pre-ffn inputs per layer for Stage 4A/4B
    ffn_inputs: list[list[torch.Tensor]] = [[] for _ in range(L)]
    ffn_outputs: list[list[torch.Tensor]] = [[] for _ in range(L)]

    def _make_hook(li):
        def _hk(mod, args, out):
            if li >= num_dense_layers:
                ffn_inputs[li].append(args[0].reshape(-1, H).to(torch.float16).cpu())
                ffn_outputs[li].append(out.reshape(-1, H).to(torch.float16).cpu())
        return _hk

    handles = [layers[i].mlp.register_forward_hook(_make_hook(i)) for i in range(L)]
    for row in x_buf:
        model.model.language_model(input_ids=row[None].to(device), use_cache=False)
    for h in handles:
        h.remove()
    torch.cuda.empty_cache()
    print(f"[afmoe-conv] Captured {n_seen} tokens x {L - num_dense_layers} MoE layers in {time.time()-t0:.1f}s", flush=True)

    for i in range(num_dense_layers, L):
        lt0 = time.time()
        mlp = layers[i].mlp
        X_all = torch.cat(ffn_inputs[i], dim=0)
        Y_all = torch.cat(ffn_outputs[i], dim=0)
        ffn_inputs[i].clear()
        ffn_outputs[i].clear()

        gw = mlp.gate_proj.weight.data.to(device)
        uw = mlp.up_proj.weight.data.to(device)
        dw = mlp.down_proj.weight.data.to(device)

        # 1) Partition into shared_expert + E balanced experts
        core_idx, exp_idx = partition_layer(gw, uw, dw, X_all, d_exp, n_shared, n_experts, sample_tokens=4096, seed=i)
        gate_sh = gw[core_idx].contiguous()
        up_sh = uw[core_idx].contiguous()
        down_sh = dw[:, core_idx].contiguous()
        gate_exps = gw[exp_idx.reshape(-1)].view(n_experts, d_exp, H).contiguous()
        up_exps = uw[exp_idx.reshape(-1)].view(n_experts, d_exp, H).contiguous()
        down_exps = dw[:, exp_idx.reshape(-1)].view(H, n_experts, d_exp).permute(1, 0, 2).contiguous()

        # 2) Compute per-expert outputs on subset for fast router fitting
        T_r = min(X_all.shape[0], 6144)
        Xr = X_all[:T_r].to(device, dtype=gw.dtype)
        Yr = Y_all[:T_r].to(device, dtype=torch.float32)
        a_sh_r = F.silu(Xr @ gate_sh.T) * (Xr @ up_sh.T)
        Y_sh_r = (a_sh_r @ down_sh.T).to(torch.float16)
        e_norms = torch.empty((T_r, n_experts), device=device, dtype=torch.float32)
        Y_exps_r = None
        if router_steps > 0:
            # Allocate on GPU if fits (T_r=6144, E=64, H=6656 fp16 = 5.2 GB; if E=128 keep on CPU fp16!)
            est_gb = T_r * n_experts * H * 2 / 1e9
            y_dev = device if est_gb < 10.0 else "cpu"
            Y_exps_r = torch.empty((T_r, n_experts, H), device=y_dev, dtype=torch.float16)
        for e in range(n_experts):
            ae = F.silu(Xr @ gate_exps[e].T) * (Xr @ up_exps[e].T)
            ye = ae @ down_exps[e].T
            e_norms[:, e] = ye.float().norm(dim=-1)
            if Y_exps_r is not None:
                Y_exps_r[:, e, :] = ye.to(dtype=torch.float16, device=Y_exps_r.device)

        # 3) Stage 4A: closed-form Ridge router
        W_r, b_s = fit_ridge_router(Xr, e_norms, lam=1e-2, gain=4.0)

        # 4) Stage 4B: straight-through top-k sigmoid router optimization
        if router_steps > 0 and Y_exps_r is not None:
            W_r, b_s = optimize_router_ste(
                Xr, Yr, Y_sh_r, Y_exps_r, W_r, b_s, k=k, route_scale=route_scale,
                steps=router_steps, batch_size=min(1024, T_r), lr=2e-3, aux_rank_w=0.05, seed=i,
            )
            del Y_exps_r

        # 5) Exact closed-form Ridge refit of (D_sh, D_exps)
        rel_before = rel_after = math.nan
        if do_ridge_d:
            down_sh_new, down_exps_new, rel_before, rel_after = ridge_refit_down(
                X_all, Y_all, gate_sh, up_sh, down_sh, gate_exps, up_exps, down_exps,
                W_r, b_s, k=k, route_scale=route_scale, lam_rel=1e-3, chunk=1024,
            )
            down_sh, down_exps = down_sh_new, down_exps_new
        else:
            # Measure MSE without refit
            se = ye_tot = 0.0
            for t0c in range(0, min(2048, X_all.shape[0]), 512):
                xc = X_all[t0c : t0c + 512].to(device)
                yc = Y_all[t0c : t0c + 512].to(device, dtype=torch.float32)
                yp = afmoe_forward_layer(xc, gate_sh, up_sh, down_sh, gate_exps, up_exps, down_exps, W_r, b_s, k, route_scale).float()
                se += (yc - yp).pow(2).sum().item()
                ye_tot += yc.pow(2).sum().item()
            rel_before = rel_after = se / max(ye_tot, 1e-12)

        moe_layers[i] = dict(
            gate_sh=gate_sh.cpu().to(torch.bfloat16),
            up_sh=up_sh.cpu().to(torch.bfloat16),
            down_sh=down_sh.cpu().to(torch.bfloat16),
            gate_exps=gate_exps.cpu().to(torch.bfloat16),
            up_exps=up_exps.cpu().to(torch.bfloat16),
            down_exps=down_exps.cpu().to(torch.bfloat16),
            router_w=W_r.cpu().to(torch.bfloat16),
            expert_bias=b_s.cpu().to(torch.float32),
            core_idx=core_idx.cpu(),
            exp_idx=exp_idx.cpu(),
        )
        layer_logs.append(dict(layer=i, rel_mse_before=round(rel_before, 5), rel_mse_after=round(rel_after, 5), sec=round(time.time() - lt0, 2)))
        if i % 8 == 0 or i == L - 1:
            print(f"  L{i:02d}/{L-1}: rel_mse {rel_before:.4f} -> {rel_after:.4f} ({time.time()-lt0:.1f}s, total {time.time()-t0:.1f}s)", flush=True)
        del X_all, Y_all, Xr, Yr, Y_sh_r, e_norms
        torch.cuda.empty_cache()

    avg_b = sum(r["rel_mse_before"] for r in layer_logs) / len(layer_logs)
    avg_a = sum(r["rel_mse_after"] for r in layer_logs) / len(layer_logs)
    print(f"[afmoe-conv] DONE in {time.time()-t0:.1f}s | avg rel_mse {avg_b:.4f} -> {avg_a:.4f}", flush=True)
    return dict(
        moe_layers=moe_layers,
        layer_logs=layer_logs,
        avg_rel_mse_before=avg_b,
        avg_rel_mse_after=avg_a,
        config=dict(
            d_exp=d_exp, n_shared=n_shared, n_experts=n_experts, k=k,
            num_dense_layers=num_dense_layers, route_scale=route_scale,
            router_steps=router_steps, do_ridge_d=do_ridge_d,
            active_frac=(n_shared + k) * d_exp / N,
        ),
    )


class AfmoePatch:
    """Temporarily replace Muse-Glimmer MLP forwards with exact `llama.cpp` `afmoe` MoE computation."""

    def __init__(self, lm, converted: dict[str, Any], device: str = "cuda"):
        self.lm = lm
        self.conv = converted
        self.device = device
        self.gpu_cache: dict[int, dict[str, torch.Tensor]] = {}

    def __enter__(self):
        cfg = self.conv["config"]
        k = int(cfg["k"])
        rs = float(cfg["route_scale"])
        for i, d in self.conv["moe_layers"].items():
            gd = {key: val.to(self.device) for key, val in d.items() if key not in ("core_idx", "exp_idx")}
            self.gpu_cache[i] = gd
            def _make(gd=gd):
                def _fwd(x):
                    return afmoe_forward_layer(
                        x, gd["gate_sh"], gd["up_sh"], gd["down_sh"],
                        gd["gate_exps"], gd["up_exps"], gd["down_exps"],
                        gd["router_w"], gd["expert_bias"], k=k, route_scale=rs,
                    )
                return _fwd
            self.lm.layers[i].mlp.forward = _make()
        return self

    def __exit__(self, *args):
        for i in self.conv["moe_layers"]:
            self.lm.layers[i].mlp.__dict__.pop("forward", None)
        self.gpu_cache.clear()
        torch.cuda.empty_cache()
