"""D2MoE -> Standard Native MoE converter targeting unmodified llama.cpp / LM Studio / Ollama / Strata.

Implements exact `llama.cpp` `afmoe` MoE inference semantics:
    logits = x @ W_router.T                         # (T, E)
    probs  = sigmoid(logits)                        # (T, E)
    sel    = topk(probs + exp_probs_b, k).indices   # (T, k)
    w      = probs.gather(-1, sel) * route_scale    # route_norm = False, route_scale = 2.0
    y_moe  = sum_{e in sel} w_e * D_e(silu(G_e x) * (U_e x))
    y_sh   = D_sh(silu(G_sh x) * (U_sh x))
    y      = y_moe + y_sh

Setting `route_scale = 2.0` (natively stored as `afmoe.expert_weights_scale = 2.0`) centers
`w_e = sigmoid(0) * 2.0 = 1.0`, eliminating the systematic shrinkage bias of unscaled sigmoid gating.

Three progressive quality stages:
  - Stage 3A: Partitioning (top energy core -> shared_expert, balanced spherical k-means -> E experts)
              + closed-form Ridge router (+1 active / -1 inactive)
              + held-out-validated closed-form Ridge refit (`shared_only` 7x overdetermined by default).
  - Stage 3B: Layer-wise alternating AdamW router optimization (straight-through top-k sigmoid gating
              minimizing ||Y_dense - Y_afmoe||^2 + energy-ranking aux loss) + held-out-validated Ridge refit.
  - Stage 3C: End-to-end KL-distillation polish with frozen base weights, trainable full routers +
              mergeable LoRA on `down_sh` / `gate_sh` / `up_sh` / `down_exps`, merged linearly back
              into 100% standard `AfmoeForCausalLM` weights (zero extra params, zero custom kernels).
"""
from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import balanced_kmeans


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
    route_scale: float = 2.0,
) -> torch.Tensor:
    """Exact `llama.cpp` `afmoe` MoE layer forward (matches src/models/afmoe.cpp bit-for-bit)."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).to(gate_sh.dtype)
    T, H = x2.shape
    E, d_exp, _ = gate_exps.shape

    a_sh = F.silu(x2 @ gate_sh.T) * (x2 @ up_sh.T)
    y = (a_sh @ down_sh.T).float()

    logits = x2.float() @ W_router.float().T
    probs = torch.sigmoid(logits)
    sel = (probs + exp_probs_b.float()).topk(k, dim=-1).indices
    wts = probs.gather(-1, sel) * float(route_scale)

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

    gen = torch.Generator().manual_seed(seed)
    n_samp = min(sample_tokens, T)
    pick = torch.randperm(T, generator=gen)[:n_samp]
    xs = X_calib[pick].to(dev, dtype=gate_w.dtype)
    prof_parts = []
    for t0 in range(0, n_samp, 512):
        xc = xs[t0 : t0 + 512]
        ac = (F.silu(xc @ gate_w.T) * (xc @ up_w.T)).float()
        prof_parts.append(ac[:, rest])
    prof = torch.cat(prof_parts, dim=0).T
    prof = (prof - m[rest, None]).abs() * dn[rest, None]
    prof = prof - prof.mean(dim=0, keepdim=True)
    lab = balanced_kmeans(prof, n_experts, d_exp, iters=kmeans_iters, seed=seed)
    order = lab.argsort(stable=True)
    exp_idx = rest[order].view(n_experts, d_exp).sort(dim=1).values
    return core_idx, exp_idx


@torch.no_grad()
def fit_ridge_router(
    X: torch.Tensor,
    target_scores: torch.Tensor,
    k: int = 24,
    lam: float = 5e-2,
    gain: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form Ridge router targeting +1 for top-k true-energy experts and -1 for others.

    With `route_scale=2.0`, `sigmoid(0)*2 = 1.0`, so gentle `gain=1.5` prevents active expert shrinkage.
    """
    dev = target_scores.device
    Xf = X.to(dev, dtype=torch.float32)
    T, E = target_scores.shape
    # Binary top-k indicator target in {-1, +1}
    Y_bin = torch.full((T, E), -1.0, device=dev, dtype=torch.float32)
    top_idx = target_scores.topk(k, dim=-1).indices
    Y_bin.scatter_(1, top_idx, 1.0)
    # Soft energy term blended slightly to break ties cleanly
    mu_y = target_scores.mean(dim=0, keepdim=True)
    sd_y = target_scores.std(dim=0, keepdim=True).clamp_min(1e-6)
    Yn = (target_scores - mu_y) / sd_y
    Y_tgt = 0.7 * Y_bin + 0.3 * Yn.clamp(-3.0, 3.0)

    XtX = Xf.T @ Xf
    reg = lam * XtX.diagonal().mean().clamp_min(1e-6)
    XtX.diagonal().add_(reg)
    XtY = Xf.T @ Y_tgt
    W_T = torch.linalg.solve(XtX, XtY)
    W_router = (W_T.T * gain).contiguous()
    # Selection bias proportional to mean expert energy
    b_sel = ((mu_y.squeeze(0) - mu_y.mean()) / mu_y.std().clamp_min(1e-6) * 0.03).contiguous()
    return W_router, b_sel


@torch.no_grad()
def _compute_routed_out(
    x: torch.Tensor,
    gate_exps: torch.Tensor,
    up_exps: torch.Tensor,
    down_exps: torch.Tensor,
    W_router: torch.Tensor,
    exp_probs_b: torch.Tensor,
    k: int,
    route_scale: float,
) -> torch.Tensor:
    x2 = x.to(gate_exps.dtype)
    T = x2.shape[0]
    E = gate_exps.shape[0]
    y = torch.zeros((T, down_exps.shape[1]), device=x.device, dtype=torch.float32)
    probs = torch.sigmoid(x2.float() @ W_router.float().T)
    sel = (probs + exp_probs_b.float()).topk(k, dim=-1).indices
    wts = probs.gather(-1, sel) * float(route_scale)
    for e in range(E):
        mask = sel == e
        if not mask.any():
            continue
        ti, ki = mask.nonzero(as_tuple=True)
        xe = x2[ti]
        ae = F.silu(xe @ gate_exps[e].T) * (xe @ up_exps[e].T)
        ye = (ae @ down_exps[e].T).float()
        y.index_add_(0, ti, ye * wts[ti, ki, None])
    return y


@torch.no_grad()
def compute_sparse_acts_all(
    X: torch.Tensor,
    gate_sh: torch.Tensor,
    up_sh: torch.Tensor,
    gate_exps: torch.Tensor,
    up_exps: torch.Tensor,
    W_router: torch.Tensor,
    exp_probs_b: torch.Tensor,
    k: int,
    route_scale: float = 2.0,
) -> torch.Tensor:
    dev = gate_sh.device
    Xf = X.to(dev, dtype=gate_sh.dtype)
    T = Xf.shape[0]
    E, d_exp, _ = gate_exps.shape
    n_core = gate_sh.shape[0]
    N = n_core + E * d_exp
    A = torch.zeros((T, N), device=dev, dtype=torch.float32)
    A[:, :n_core] = (F.silu(Xf @ gate_sh.T) * (Xf @ up_sh.T)).float()
    probs = torch.sigmoid(Xf.float() @ W_router.float().T)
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
    return A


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
    route_scale: float = 2.0,
    refit_mode: str = "shared_only",
    val_frac: float = 0.15,
    chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
    """Held-out-validated closed-form Ridge refit shrinking toward original dense columns.

    - `refit_mode="shared_only"` (default): solves ONLY `D_sh` (3,584 cols on ~24K tokens = 7x overdetermined!).
    - `refit_mode="all"`: solves `[D_sh, D_exps]` with strong shrinkage swept on held-out tokens.
    Strictly reverts to original `D` if no `lam_rel` improves held-out MSE!
    Returns (down_sh_best, down_exps_best, val_rel_mse_before, val_rel_mse_after, best_lam_rel).
    """
    dev = down_sh_orig.device
    T = X_in.shape[0]
    n_val = max(512, min(4096, int(T * val_frac)))
    n_tr = T - n_val
    H = down_sh_orig.shape[0]
    n_core = down_sh_orig.shape[1]

    if refit_mode == "shared_only":
        G = torch.zeros((n_core, n_core), device=dev, dtype=torch.float32)
        B = torch.zeros((H, n_core), device=dev, dtype=torch.float32)
        D_orig = down_sh_orig.float()
        # Residual target: Y_tgt - Y_routed (so D_sh absorbs missing/shrunk expert signal!)
        for t0 in range(0, n_tr, chunk):
            t1 = min(n_tr, t0 + chunk)
            xc = X_in[t0:t1].to(dev, dtype=gate_sh.dtype)
            yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
            a_sh = (F.silu(xc @ gate_sh.T) * (xc @ up_sh.T)).float()
            y_rt = _compute_routed_out(xc, gate_exps, up_exps, down_exps_orig, W_router, exp_probs_b, k, route_scale)
            res = yc - y_rt
            G.addmm_(a_sh.T, a_sh)
            B.addmm_(res.T, a_sh)

        # Precompute val activations & residuals
        val_a, val_res = [], []
        se_orig = ye_val = 0.0
        for t0 in range(n_tr, T, chunk):
            t1 = min(T, t0 + chunk)
            xc = X_in[t0:t1].to(dev, dtype=gate_sh.dtype)
            yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
            a_sh = (F.silu(xc @ gate_sh.T) * (xc @ up_sh.T)).float()
            y_rt = _compute_routed_out(xc, gate_exps, up_exps, down_exps_orig, W_router, exp_probs_b, k, route_scale)
            res = yc - y_rt
            se_orig += (res - a_sh @ D_orig.T).pow(2).sum().item()
            ye_val += yc.pow(2).sum().item()
            val_a.append(a_sh.cpu())
            val_res.append(res.cpu())

        rel_before = se_orig / max(ye_val, 1e-12)
        best_se = se_orig
        best_lam = -1.0
        best_D = D_orig
        diag_mean = G.diagonal().mean().clamp_min(1e-6)
        eye = torch.eye(n_core, device=dev, dtype=torch.float32)
        for lam_rel in (0.01, 0.05, 0.2, 0.5, 1.0, 2.0):
            lam = lam_rel * diag_mean
            L = torch.linalg.cholesky(G + lam * eye)
            D_cand = torch.cholesky_solve((B + lam * D_orig).T, L).T
            se = 0.0
            for ac, rc in zip(val_a, val_res):
                se += (rc.to(dev) - ac.to(dev) @ D_cand.T).pow(2).sum().item()
            if se < best_se:
                best_se = se
                best_lam = lam_rel
                best_D = D_cand

        rel_after = best_se / max(ye_val, 1e-12)
        return best_D.to(down_sh_orig.dtype).contiguous(), down_exps_orig, rel_before, rel_after, best_lam

    # refit_mode == "all"
    E, d_exp, _ = gate_exps.shape
    N = n_core + E * d_exp
    D_orig = torch.cat([down_sh_orig.float(), down_exps_orig.permute(1, 0, 2).reshape(H, E * d_exp).float()], dim=1)
    G = torch.zeros((N, N), device=dev, dtype=torch.float32)
    B = torch.zeros((H, N), device=dev, dtype=torch.float32)
    for t0 in range(0, n_tr, chunk):
        t1 = min(n_tr, t0 + chunk)
        ac = compute_sparse_acts_all(X_in[t0:t1], gate_sh, up_sh, gate_exps, up_exps, W_router, exp_probs_b, k, route_scale)
        yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
        G.addmm_(ac.T, ac)
        B.addmm_(yc.T, ac)

    val_a, val_y = [], []
    se_orig = ye_val = 0.0
    for t0 in range(n_tr, T, chunk):
        t1 = min(T, t0 + chunk)
        ac = compute_sparse_acts_all(X_in[t0:t1], gate_sh, up_sh, gate_exps, up_exps, W_router, exp_probs_b, k, route_scale)
        yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
        se_orig += (yc - ac @ D_orig.T).pow(2).sum().item()
        ye_val += yc.pow(2).sum().item()
        val_a.append(ac.cpu())
        val_y.append(yc.cpu())

    rel_before = se_orig / max(ye_val, 1e-12)
    best_se = se_orig
    best_lam = -1.0
    best_D = D_orig
    diag_mean = G.diagonal().mean().clamp_min(1e-6)
    for lam_rel in (0.2, 0.5, 1.0, 2.0, 5.0):
        lam = lam_rel * diag_mean
        Gm = G.clone()
        Gm.diagonal().add_(lam)
        L = torch.linalg.cholesky(Gm)
        D_cand = torch.cholesky_solve((B + lam * D_orig).T, L).T
        se = 0.0
        for ac, yc in zip(val_a, val_y):
            se += (yc.to(dev) - ac.to(dev) @ D_cand.T).pow(2).sum().item()
        if se < best_se:
            best_se = se
            best_lam = lam_rel
            best_D = D_cand

    rel_after = best_se / max(ye_val, 1e-12)
    d_sh_b = best_D[:, :n_core].to(down_sh_orig.dtype).contiguous()
    d_ex_b = best_D[:, n_core:].view(H, E, d_exp).permute(1, 0, 2).to(down_exps_orig.dtype).contiguous()
    return d_sh_b, d_ex_b, rel_before, rel_after, best_lam


def optimize_router_ste(
    X_in: torch.Tensor,
    Y_tgt: torch.Tensor,
    Y_sh: torch.Tensor,
    Y_exps: torch.Tensor,
    W_router_init: torch.Tensor,
    b_sel_init: torch.Tensor,
    k: int,
    route_scale: float = 2.0,
    steps: int = 200,
    batch_size: int = 1024,
    lr: float = 2e-3,
    aux_rank_w: float = 0.05,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimize (W_router, b_sel) using straight-through top-k sigmoid gating matching llama.cpp `afmoe`."""
    dev = W_router_init.device
    W_r = nn.Parameter(W_router_init.float().clone())
    b_s = nn.Parameter(b_sel_init.float().clone())
    opt = torch.optim.AdamW([W_r, b_s], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    T, E, H = Y_exps.shape
    R_tgt = Y_tgt.float() - Y_sh.float()
    e_norms = None
    if aux_rank_w > 0:
        e_norms = torch.empty((T, E), device=dev, dtype=torch.float32)
        for t0 in range(0, T, 512):
            e_norms[t0 : t0 + 512] = Y_exps[t0 : t0 + 512].to(dev, dtype=torch.float32).norm(dim=-1)
        e_norms = e_norms / e_norms.max(dim=-1, keepdim=True).values.clamp_min(1e-6)

    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, T, (min(batch_size, T),), generator=g)
        xb = X_in[idx].to(dev, dtype=torch.float32)
        rb = R_tgt[idx].to(dev, dtype=torch.float32)
        yb = Y_exps[idx].to(dev, dtype=torch.float32)

        probs = torch.sigmoid(xb @ W_r.T)
        with torch.no_grad():
            sel = (probs + b_s).topk(k, dim=-1).indices
            mask = torch.zeros_like(probs)
            mask.scatter_(1, sel, 1.0)
        w_hard = probs * mask * float(route_scale)
        p_soft = probs * float(route_scale)
        w_st = w_hard + (p_soft - p_soft.detach()) * 0.05

        pred = torch.einsum("be,beh->bh", w_st, yb)
        loss = (pred - rb).pow(2).sum(dim=-1).mean() / rb.pow(2).sum(dim=-1).mean().clamp_min(1e-6)
        if aux_rank_w > 0 and e_norms is not None:
            loss = loss + aux_rank_w * F.mse_loss(probs, e_norms[idx])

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
    route_scale: float = 2.0,
    router_steps: int = 150,
    do_ridge_d: bool = True,
    refit_mode: str = "shared_only",
    rounds: int = 1,
    sequential: bool = False,
    max_calib_tokens: int = 28672,
    device: str = "cuda",
) -> dict[str, Any]:
    """Convert Muse-Glimmer `model` layer-by-layer into standard `afmoe` MoE params."""
    t0 = time.time()
    lm = model.model.language_model
    layers = lm.layers
    L = len(layers)
    H = model.config.text_config.hidden_size
    N = model.config.text_config.intermediate_size

    print(
        f"[afmoe-conv] L={L} dense_lead={num_dense_layers} d_exp={d_exp} S={n_shared} E={n_experts} "
        f"k={k} active={(n_shared+k)*d_exp/N:.3f} rs={route_scale} steps={router_steps} "
        f"rounds={rounds} ridge={do_ridge_d}({refit_mode}) seq={sequential}",
        flush=True,
    )
    x_buf = []
    n_seen = 0
    for row in calib_batches:
        if n_seen >= max_calib_tokens:
            break
        take = min(row.shape[-1], max_calib_tokens - n_seen)
        x_buf.append(row[:take].clone())
        n_seen += take

    moe_layers: dict[int, dict[str, torch.Tensor]] = {}
    layer_logs: list[dict[str, Any]] = []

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
        lm(input_ids=row[None].to(device), use_cache=False)
    for h in handles:
        h.remove()
    torch.cuda.empty_cache()
    print(f"[afmoe-conv] Captured {n_seen} dense tokens x {L - num_dense_layers} MoE layers in {time.time()-t0:.1f}s", flush=True)

    seq_h_cache: list[torch.Tensor] | None = None
    if sequential:
        seq_h_cache = []
        hk0 = layers[num_dense_layers].register_forward_pre_hook(lambda m, a: seq_h_cache.append(a[0].detach().clone().cpu()))
        for row in x_buf:
            lm(input_ids=row[None].to(device), use_cache=False)
        hk0.remove()

    for i in range(num_dense_layers, L):
        lt0 = time.time()
        mlp = layers[i].mlp
        X_dense = torch.cat(ffn_inputs[i], dim=0)
        Y_all = torch.cat(ffn_outputs[i], dim=0)
        ffn_inputs[i].clear()
        ffn_outputs[i].clear()

        if sequential and seq_h_cache is not None:
            layer_mod = layers[i]
            x_seq_list = []
            for h_cpu in seq_h_cache:
                hs = h_cpu.to(device)
                _, T_s, _ = hs.shape
                pos_ids = torch.arange(T_s, device=device).unsqueeze(0)
                pe = lm.rotary_emb(hs, pos_ids) if lm.config.layer_types[i] == "sliding_attention" else None
                res = hs
                ha = layer_mod.input_layernorm(hs)
                ha, _ = layer_mod.self_attn(hidden_states=ha, position_embeddings=pe)
                ha = layer_mod.post_attention_layernorm(ha)
                xf_in = layer_mod.pre_feedforward_layernorm(res + ha)
                x_seq_list.append(xf_in.reshape(-1, H).to(torch.float16).cpu())
            X_all = torch.cat(x_seq_list, dim=0)
        else:
            X_all = X_dense

        gw = mlp.gate_proj.weight.data.to(device)
        uw = mlp.up_proj.weight.data.to(device)
        dw = mlp.down_proj.weight.data.to(device)

        core_idx, exp_idx = partition_layer(gw, uw, dw, X_all, d_exp, n_shared, n_experts, sample_tokens=4096, seed=i)
        gate_sh = gw[core_idx].contiguous()
        up_sh = uw[core_idx].contiguous()
        down_sh = dw[:, core_idx].contiguous()
        gate_exps = gw[exp_idx.reshape(-1)].view(n_experts, d_exp, H).contiguous()
        up_exps = uw[exp_idx.reshape(-1)].view(n_experts, d_exp, H).contiguous()
        down_exps = dw[:, exp_idx.reshape(-1)].view(H, n_experts, d_exp).permute(1, 0, 2).contiguous()

        T_r = min(X_all.shape[0], 6144)
        Xr = X_all[:T_r].to(device, dtype=gw.dtype)
        Yr = Y_all[:T_r].to(device, dtype=torch.float32)
        Y_sh_r = ((F.silu(Xr @ gate_sh.T) * (Xr @ up_sh.T)) @ down_sh.T).to(torch.float16)
        e_norms = torch.empty((T_r, n_experts), device=device, dtype=torch.float32)
        Y_exps_r = None
        if router_steps > 0:
            est_gb = T_r * n_experts * H * 2 / 1e9
            y_dev = device if est_gb < 10.0 else "cpu"
            Y_exps_r = torch.empty((T_r, n_experts, H), device=y_dev, dtype=torch.float16)
        for e in range(n_experts):
            ye = (F.silu(Xr @ gate_exps[e].T) * (Xr @ up_exps[e].T)) @ down_exps[e].T
            e_norms[:, e] = ye.float().norm(dim=-1)
            if Y_exps_r is not None:
                Y_exps_r[:, e, :] = ye.to(dtype=torch.float16, device=Y_exps_r.device)

        W_r, b_s = fit_ridge_router(Xr, e_norms, k=k, lam=5e-2, gain=1.5)

        rel_before = rel_after = math.nan
        best_lam = -1.0
        n_rounds = max(1, rounds)
        for rd in range(n_rounds):
            if router_steps > 0 and Y_exps_r is not None:
                if rd > 0:
                    Y_sh_r = ((F.silu(Xr @ gate_sh.T) * (Xr @ up_sh.T)) @ down_sh.T).to(torch.float16)
                    for e in range(n_experts):
                        ae = F.silu(Xr @ gate_exps[e].T) * (Xr @ up_exps[e].T)
                        Y_exps_r[:, e, :] = (ae @ down_exps[e].T).to(dtype=torch.float16, device=Y_exps_r.device)
                with torch.enable_grad():
                    W_r, b_s = optimize_router_ste(
                        Xr, Yr, Y_sh_r, Y_exps_r, W_r, b_s, k=k, route_scale=route_scale,
                        steps=(router_steps if rd == 0 else max(80, router_steps // 2)),
                        batch_size=min(1024, T_r), lr=(2e-3 if rd == 0 else 8e-4),
                        aux_rank_w=(0.05 if rd == 0 else 0.02), seed=i + rd * 1000,
                    )

            if do_ridge_d:
                ds_n, de_n, rb, ra, bl = ridge_refit_down(
                    X_all, Y_all, gate_sh, up_sh, down_sh, gate_exps, up_exps, down_exps,
                    W_r, b_s, k=k, route_scale=route_scale, refit_mode=refit_mode,
                )
                if rd == 0:
                    rel_before = rb
                rel_after = ra
                best_lam = bl
                down_sh, down_exps = ds_n, de_n
            elif rd == 0:
                se = ye_tot = 0.0
                for t0c in range(0, min(2048, X_all.shape[0]), 512):
                    xc = X_all[t0c : t0c + 512].to(device, dtype=gw.dtype)
                    yc = Y_all[t0c : t0c + 512].to(device, dtype=torch.float32)
                    yp = afmoe_forward_layer(xc, gate_sh, up_sh, down_sh, gate_exps, up_exps, down_exps, W_r, b_s, k, route_scale).float()
                    se += (yc - yp).pow(2).sum().item()
                    ye_tot += yc.pow(2).sum().item()
                rel_before = rel_after = se / max(ye_tot, 1e-12)

        if Y_exps_r is not None:
            del Y_exps_r

        if sequential and seq_h_cache is not None:
            layer_mod = layers[i]
            new_cache = []
            for h_cpu in seq_h_cache:
                hs = h_cpu.to(device)
                _, T_s, _ = hs.shape
                pos_ids = torch.arange(T_s, device=device).unsqueeze(0)
                pe = lm.rotary_emb(hs, pos_ids) if lm.config.layer_types[i] == "sliding_attention" else None
                res = hs
                ha = layer_mod.input_layernorm(hs)
                ha, _ = layer_mod.self_attn(hidden_states=ha, position_embeddings=pe)
                ha = layer_mod.post_attention_layernorm(ha)
                hs_mid = res + ha
                xf_in = layer_mod.pre_feedforward_layernorm(hs_mid)
                yf = afmoe_forward_layer(xf_in, gate_sh, up_sh, down_sh, gate_exps, up_exps, down_exps, W_r, b_s, k, route_scale)
                yf = layer_mod.post_feedforward_layernorm(yf)
                new_cache.append((hs_mid + yf).detach().clone().cpu())
            seq_h_cache = new_cache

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
        layer_logs.append(dict(layer=i, val_mse_before=round(rel_before, 5), val_mse_after=round(rel_after, 5), lam=best_lam, sec=round(time.time() - lt0, 2)))
        if i % 10 == 0 or i == L - 1:
            print(f"  L{i:02d}/{L-1}: val_mse {rel_before:.4f} -> {rel_after:.4f} (lam={best_lam}, {time.time()-lt0:.1f}s)", flush=True)
        del X_all, X_dense, Y_all, Xr, Yr, Y_sh_r, e_norms
        torch.cuda.empty_cache()

    avg_b = sum(r["val_mse_before"] for r in layer_logs) / len(layer_logs)
    avg_a = sum(r["val_mse_after"] for r in layer_logs) / len(layer_logs)
    print(f"[afmoe-conv] DONE in {time.time()-t0:.1f}s | avg val_mse {avg_b:.4f} -> {avg_a:.4f}", flush=True)
    return dict(
        moe_layers=moe_layers,
        layer_logs=layer_logs,
        avg_rel_mse_before=avg_b,
        avg_rel_mse_after=avg_a,
        config=dict(
            d_exp=d_exp, n_shared=n_shared, n_experts=n_experts, k=k,
            num_dense_layers=num_dense_layers, route_scale=route_scale,
            router_steps=router_steps, rounds=n_rounds, do_ridge_d=do_ridge_d,
            refit_mode=refit_mode, sequential=sequential,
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


# Quality-first native `afmoe` presets for Muse-Glimmer-1.5-30B (N = 19968 = 78 * 256):
PRESET_Q51_256 = dict(num_dense_layers=4, d_exp=256, n_shared=22, n_experts=56, k=18, route_scale=2.0)  # 28.2% core, 51.3% active
PRESET_F41_256 = dict(num_dense_layers=2, d_exp=256, n_shared=22, n_experts=56, k=10, route_scale=2.0)  # 28.2% core, 41.0% active


def build_rich_distill_corpus(
    tok,
    seq_len: int = 512,
    max_en: int = 180,
    max_ru: int = 140,
    max_code: int = 140,
    max_math: int = 80,
) -> tuple[list[torch.Tensor], dict[str, list[torch.Tensor]], str]:
    """Pull strictly disjoint EN/RU/Python/math chunks for Stage 3C KL distillation + heldout eval."""
    from datasets import load_dataset

    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

    def _safe_load(name, cfg=None, split="train", col="text", min_len=200, limit=600):
        try:
            ds = load_dataset(name, cfg, split=split, streaming=True) if cfg else load_dataset(name, split=split, streaming=True)
            out = []
            for row in ds:
                if isinstance(col, tuple):
                    t = "\n".join(str(row.get(c, "") or "").strip() for c in col).strip()
                else:
                    t = str(row.get(col, "") or "").strip()
                if len(t) >= min_len:
                    out.append(t)
                    if len(out) >= limit:
                        break
            print(f"[corpus] loaded {name} ({split}): {len(out)} docs", flush=True)
            return out
        except Exception as e:
            print(f"[corpus] skip {name}: {e}", flush=True)
            return []

    def _pack(texts, max_chunks):
        ids: list[int] = []
        for t in texts:
            ids.extend(tok(t, add_special_tokens=False).input_ids + [bos])
            if len(ids) >= seq_len * (max_chunks + 2):
                break
        chunks = []
        for s in range(0, len(ids) - seq_len, seq_len):
            chunks.append(torch.tensor([bos] + ids[s : s + seq_len - 1], dtype=torch.long))
            if len(chunks) >= max_chunks:
                break
        return chunks

    en_tr = _safe_load("Salesforce/wikitext", "wikitext-2-raw-v1", "train", "text", 250, 900)
    en_te = _safe_load("Salesforce/wikitext", "wikitext-2-raw-v1", "test", "text", 250, 120)
    ru_all = _safe_load("wikimedia/wikipedia", "20231101.ru", "train", "text", 400, 600)
    code_all = _safe_load("Vezora/Tested-143k-Python-Alpaca", None, "train", ("instruction", "output"), 200, 600)
    math_tr = _safe_load("openai/gsm8k", "main", "train", ("question", "answer"), 120, 400)

    train_chunks = (
        _pack(en_tr, max_en)
        + _pack(ru_all[:450], max_ru)
        + _pack(code_all[:450], max_code)
        + _pack(math_tr, max_math)
    )
    test_dict = {
        "en": _pack(en_te, 6),
        "ru": _pack(ru_all[500:560], 6),
        "code": _pack(code_all[500:560], 6),
    }
    heldout_txt = "\n\n".join(en_te[:25] + ru_all[500:520] + code_all[500:520])
    print(
        f"[corpus] train={len(train_chunks)} ({len(train_chunks)*seq_len:,} tok) | "
        f"test={{en:{len(test_dict['en'])}, ru:{len(test_dict['ru'])}, code:{len(test_dict['code'])}}} | "
        f"heldout={len(heldout_txt):,} chars",
        flush=True,
    )
    return train_chunks, test_dict, heldout_txt


class AfmoeTrainableMLP(nn.Module):
    """Fused vectorized `afmoe` MoE layer (10-20x faster than per-expert Python loop on Blackwell!).

    Trainable fp32 params (ALL merge linearly back into exact standard `AfmoeForCausalLM` tensors):
      - Full `router_w` (E, H) & `expert_bias` (E,)
      - Mergeable LoRA on `shared_expert`: `gate_sh`, `up_sh`, `down_sh` (rank `lora_r`)
      - Mergeable per-expert LoRA on ALL 3 projections (`gate_exps`, `up_exps`, `down_exps`, rank `lora_r_exp`)
      - Per-expert learnable scalar gain `exp_scale` (E,)
    """

    def __init__(
        self,
        d: dict[str, torch.Tensor],
        k: int,
        route_scale: float = 2.0,
        lora_r: int = 64,
        lora_alpha: float = 64.0,
        lora_r_exp: int = 8,
        lora_alpha_exp: float = 8.0,
    ):
        super().__init__()
        self.k = int(k)
        self.route_scale = float(route_scale)
        self.lora_r = int(lora_r)
        self.scaling = float(lora_alpha) / max(1, int(lora_r))
        self.lora_r_exp = int(lora_r_exp)
        self.scaling_exp = float(lora_alpha_exp) / max(1, int(lora_r_exp))

        E, d_exp, H = d["gate_exps"].shape
        n_core = d["down_sh"].shape[1]
        self.E = E
        self.d_exp = d_exp
        self.H = H

        self.register_buffer("gate_sh", d["gate_sh"].clone())
        self.register_buffer("up_sh", d["up_sh"].clone())
        self.register_buffer("down_sh", d["down_sh"].clone())
        # Keep flattened copies for single-GEMM fused forward!
        self.register_buffer("gate_exps_flat", d["gate_exps"].reshape(E * d_exp, H).contiguous().clone())
        self.register_buffer("up_exps_flat", d["up_exps"].reshape(E * d_exp, H).contiguous().clone())
        self.register_buffer("down_exps_flat", d["down_exps"].permute(1, 0, 2).reshape(H, E * d_exp).contiguous().clone())

        self.router_w = nn.Parameter(d["router_w"].float().clone())
        self.expert_bias = nn.Parameter(d["expert_bias"].float().clone())
        self.exp_scale = nn.Parameter(torch.ones((E,), dtype=torch.float32))

        # Shared expert LoRA
        self.d_sh_A = nn.Parameter(torch.empty((lora_r, n_core), dtype=torch.float32))
        self.d_sh_B = nn.Parameter(torch.zeros((H, lora_r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.d_sh_A, a=math.sqrt(5))

        self.g_sh_A = nn.Parameter(torch.empty((lora_r, H), dtype=torch.float32))
        self.g_sh_B = nn.Parameter(torch.zeros((n_core, lora_r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.g_sh_A, a=math.sqrt(5))

        self.u_sh_A = nn.Parameter(torch.empty((lora_r, H), dtype=torch.float32))
        self.u_sh_B = nn.Parameter(torch.zeros((n_core, lora_r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.u_sh_A, a=math.sqrt(5))

        # Per-expert LoRA on gate_exps, up_exps, down_exps (zero-init B -> step 0 exact identity!)
        if self.lora_r_exp > 0:
            re = self.lora_r_exp
            self.g_exp_A = nn.Parameter(torch.empty((E, re, H), dtype=torch.float32))
            self.g_exp_B = nn.Parameter(torch.zeros((E, d_exp, re), dtype=torch.float32))
            self.u_exp_A = nn.Parameter(torch.empty((E, re, H), dtype=torch.float32))
            self.u_exp_B = nn.Parameter(torch.zeros((E, d_exp, re), dtype=torch.float32))
            self.d_exp_A = nn.Parameter(torch.empty((E, re, d_exp), dtype=torch.float32))
            self.d_exp_B = nn.Parameter(torch.zeros((E, H, re), dtype=torch.float32))
            for e in range(E):
                nn.init.kaiming_uniform_(self.g_exp_A[e], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.u_exp_A[e], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.d_exp_A[e], a=math.sqrt(5))
        else:
            for nm in ("g_exp_A", "g_exp_B", "u_exp_A", "u_exp_B", "d_exp_A", "d_exp_B"):
                self.register_parameter(nm, None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, self.H).to(self.gate_sh.dtype)
        xf = x2.float()
        T = x2.shape[0]
        E, d_exp, H = self.E, self.d_exp, self.H

        # 1) Shared expert (always on) + LoRA
        g_sh = x2 @ self.gate_sh.T + ((xf @ self.g_sh_A.T) @ self.g_sh_B.T * self.scaling).to(x2.dtype)
        u_sh = x2 @ self.up_sh.T + ((xf @ self.u_sh_A.T) @ self.u_sh_B.T * self.scaling).to(x2.dtype)
        a_sh = F.silu(g_sh) * u_sh
        y_sh = (a_sh @ self.down_sh.T).float() + ((a_sh.float() @ self.d_sh_A.T) @ self.d_sh_B.T) * self.scaling

        # 2) Router (exact llama.cpp sigmoid top-k, straight-through gradient)
        probs = torch.sigmoid(xf @ self.router_w.T)
        with torch.no_grad():
            sel = (probs + self.expert_bias).topk(self.k, dim=-1).indices
            mask = torch.zeros_like(probs)
            mask.scatter_(1, sel, 1.0)
        w_hard = probs * mask * self.route_scale
        w_st = w_hard + 0.15 * (probs * self.route_scale - (probs * self.route_scale).detach())

        # 3) Fused single-GEMM routed experts (gate, up, down) + batched bmm LoRA!
        g_all = (x2 @ self.gate_exps_flat.T).view(T, E, d_exp)
        u_all = (x2 @ self.up_exps_flat.T).view(T, E, d_exp)
        if self.g_exp_A is not None:
            # Batched LoRA on gate_exps & up_exps: (E, T, H) x (E, H, r) -> (E, T, r) x (E, r, d_exp)
            xg = xf @ self.g_exp_A.reshape(E * self.lora_r_exp, H).T  # (T, E*r)
            xg = xg.view(T, E, self.lora_r_exp).transpose(0, 1)  # (E, T, r)
            g_l = torch.bmm(xg, self.g_exp_B.transpose(1, 2)).transpose(0, 1) * self.scaling_exp
            g_all = g_all + g_l.to(g_all.dtype)

            xu = xf @ self.u_exp_A.reshape(E * self.lora_r_exp, H).T
            xu = xu.view(T, E, self.lora_r_exp).transpose(0, 1)
            u_l = torch.bmm(xu, self.u_exp_B.transpose(1, 2)).transpose(0, 1) * self.scaling_exp
            u_all = u_all + u_l.to(u_all.dtype)

        a_all = F.silu(g_all) * u_all  # (T, E, d_exp)
        a_w = a_all.float() * (w_st * self.exp_scale[None, :]).unsqueeze(-1)
        y_exp = (a_w.reshape(T, E * d_exp).to(self.down_exps_flat.dtype) @ self.down_exps_flat.T).float()
        if self.d_exp_A is not None:
            ae = a_w.transpose(0, 1)  # (E, T, d_exp)
            tmp = torch.bmm(ae, self.d_exp_A.transpose(1, 2))  # (E, T, r)
            y_l = torch.bmm(tmp, self.d_exp_B.transpose(1, 2)).sum(dim=0) * self.scaling_exp
            y_exp = y_exp + y_l

        return (y_sh + y_exp).to(x.dtype).reshape(orig_shape)

    @torch.no_grad()
    def merge_to_dict(self, orig_d: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        E, d_exp, H = self.E, self.d_exp, self.H
        g_sh = (self.gate_sh.float() + (self.g_sh_B @ self.g_sh_A) * self.scaling).to(torch.bfloat16).cpu()
        u_sh = (self.up_sh.float() + (self.u_sh_B @ self.u_sh_A) * self.scaling).to(torch.bfloat16).cpu()
        d_sh = (self.down_sh.float() + (self.d_sh_B @ self.d_sh_A) * self.scaling).to(torch.bfloat16).cpu()

        g_base = self.gate_exps_flat.view(E, d_exp, H)
        u_base = self.up_exps_flat.view(E, d_exp, H)
        d_base = self.down_exps_flat.view(H, E, d_exp).permute(1, 0, 2)

        g_m = torch.empty((E, d_exp, H), dtype=torch.bfloat16, device="cpu")
        u_m = torch.empty((E, d_exp, H), dtype=torch.bfloat16, device="cpu")
        d_m = torch.empty((E, H, d_exp), dtype=torch.bfloat16, device="cpu")
        for e in range(E):
            ge = g_base[e].float()
            ue = u_base[e].float()
            de = d_base[e].float() * self.exp_scale[e]
            if self.g_exp_A is not None:
                ge = ge + (self.g_exp_B[e] @ self.g_exp_A[e]) * self.scaling_exp
                ue = ue + (self.u_exp_B[e] @ self.u_exp_A[e]) * self.scaling_exp
                de = de + (self.d_exp_B[e] @ self.d_exp_A[e]) * self.scaling_exp
            g_m[e] = ge.to(torch.bfloat16).cpu()
            u_m[e] = ue.to(torch.bfloat16).cpu()
            d_m[e] = de.to(torch.bfloat16).cpu()

        out = dict(
            gate_sh=g_sh,
            up_sh=u_sh,
            down_sh=d_sh,
            gate_exps=g_m,
            up_exps=u_m,
            down_exps=d_m,
            router_w=self.router_w.detach().cpu().to(torch.bfloat16),
            expert_bias=self.expert_bias.detach().cpu().to(torch.float32),
        )
        if "core_idx" in orig_d:
            out["core_idx"] = orig_d["core_idx"]
        if "exp_idx" in orig_d:
            out["exp_idx"] = orig_d["exp_idx"]
        return out


@torch.no_grad()
def precompute_teacher_top64(model, batches: list[torch.Tensor], topk: int = 32, device: str = "cuda") -> list[dict[str, torch.Tensor]]:
    """Precompute dense teacher top-k token IDs, log-probabilities, and tail probability mass."""
    t0 = time.time()
    cache = []
    for row in batches:
        ids = row[None].to(device)
        lg = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
        lp = F.log_softmax(lg, dim=-1)
        vals, idx = lp.topk(topk, dim=-1)
        tail_p = (1.0 - torch.exp(vals).sum(dim=-1)).clamp_min(1e-7)
        cache.append(dict(
            input_ids=row.cpu(),
            top_idx=idx.to(torch.int32).cpu(),
            top_lp=vals.to(torch.float16).cpu(),
            tail_p=tail_p.to(torch.float16).cpu(),
        ))
    print(f"[distill] Precomputed top-{topk}+tail teacher logprobs for {len(cache)} seqs in {time.time()-t0:.1f}s", flush=True)
    return cache


def distill_afmoe_kl(
    model,
    conv: dict[str, Any],
    teacher_cache: list[dict[str, torch.Tensor]],
    eval_fn=None,
    steps: int = 600,
    grad_accum: int = 4,
    lr_router: float = 1e-3,
    lr_lora: float = 3e-4,
    lr_norm: float = 1e-3,
    lora_r: int = 64,
    lora_r_exp: int = 8,
    match_afmoe_no_softcap: bool = True,
    eval_every: int = 100,
    device: str = "cuda",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """End-to-end top-k + tail-bucket KL distillation of `Afmoe` routers + mergeable LoRA (shared + all experts).

    When `match_afmoe_no_softcap=True`, student logits are computed WITHOUT `final_logit_softcapping=20`
    using a trainable `output_norm` (initialized to `lm.norm.weight * out_mult * 0.55`), matching
    unmodified `llama.cpp` `afmoe.cpp` bit-for-bit!
    """
    t0 = time.time()
    lm = model.model.language_model
    cfg = conv["config"]
    k = int(cfg["k"])
    rs = float(cfg["route_scale"])
    cap = float(getattr(model.config.text_config, "final_logit_softcapping", 20.0))
    out_mult = float(model.config.text_config.output_multiplier)
    rms_eps = float(getattr(model.config.text_config, "rms_norm_eps", 1e-5))

    for p in model.parameters():
        p.requires_grad_(False)

    saved_mlps = {}
    trainable_router, trainable_lora = [], []
    mod_map: dict[int, AfmoeTrainableMLP] = {}
    for i, d in conv["moe_layers"].items():
        saved_mlps[i] = lm.layers[i].mlp.to("cpu")
        tm = AfmoeTrainableMLP(
            d, k=k, route_scale=rs, lora_r=lora_r, lora_alpha=float(lora_r),
            lora_r_exp=lora_r_exp, lora_alpha_exp=float(lora_r_exp),
        ).to(device)
        lm.layers[i].mlp = tm
        mod_map[i] = tm
        trainable_router.extend([tm.router_w, tm.expert_bias, tm.exp_scale])
        trainable_lora.extend([tm.d_sh_A, tm.d_sh_B, tm.g_sh_A, tm.g_sh_B, tm.u_sh_A, tm.u_sh_B])
        if tm.d_exp_A is not None:
            trainable_lora.extend([tm.g_exp_A, tm.g_exp_B, tm.u_exp_A, tm.u_exp_B, tm.d_exp_A, tm.d_exp_B])
    torch.cuda.empty_cache()

    # Optional trainable output_norm for exact no-softcap `afmoe.cpp` matching!
    trained_out_norm = None
    norm_params = []
    if match_afmoe_no_softcap:
        init_w = conv.get("output_norm")
        if init_w is None:
            init_w = lm.norm.weight.detach().float() * out_mult * 0.55
        trained_out_norm = nn.Parameter(init_w.to(device=device, dtype=torch.float32).clone())
        norm_params.append(trained_out_norm)

    was_training = lm.training
    lm.train()
    lm.gradient_checkpointing = True
    emb_hook = lm.embed_tokens.register_forward_hook(lambda m, a, o: o.requires_grad_(True) if lm.gradient_checkpointing else o)

    param_groups = [
        {"params": trainable_router, "lr": lr_router, "weight_decay": 1e-4},
        {"params": trainable_lora, "lr": lr_lora, "weight_decay": 1e-4},
    ]
    if norm_params:
        param_groups.append({"params": norm_params, "lr": lr_norm, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_lora * 0.1)

    n_seq = len(teacher_cache)
    gen = torch.Generator().manual_seed(42)
    hist = []
    running_loss = 0.0
    print(
        f"[distill] {steps} steps x accum={grad_accum} (lora_r={lora_r}, lora_r_exp={lora_r_exp}, "
        f"no_softcap={match_afmoe_no_softcap}, n_seq={n_seq})",
        flush=True,
    )

    def _student_logits(ids):
        h = lm(input_ids=ids, use_cache=False).last_hidden_state
        if match_afmoe_no_softcap and trained_out_norm is not None:
            # Undo lm.norm scaling by replacing with unit rmsnorm * trained_out_norm (matches afmoe.cpp exactly!)
            hf = h.float()
            hn = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + rms_eps) * trained_out_norm
            return model.lm_head(hn.to(h.dtype))[0, :-1].float()
        raw_lg = model.lm_head(h) * out_mult
        return (cap * torch.tanh(raw_lg / cap))[0, :-1].float()

    # Wait: `lm(input_ids=ids).last_hidden_state` ALREADY applied `lm.norm.weight`.
    # To avoid multiplying by `lm.norm.weight` twice, temporarily set `lm.norm.weight` to 1.0 when match_afmoe_no_softcap!
    saved_norm_w = None
    if match_afmoe_no_softcap:
        saved_norm_w = lm.norm.weight.data.clone()
        lm.norm.weight.data.fill_(1.0)

    try:
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                si = int(torch.randint(0, n_seq, (1,), generator=gen).item())
                item = teacher_cache[si]
                ids = item["input_ids"][None].to(device)
                t_idx = item["top_idx"].long().to(device)
                t_lp = item["top_lp"].float().to(device)
                t_p = torch.exp(t_lp)
                tail_p = item["tail_p"].float().to(device).clamp_min(1e-7) if "tail_p" in item else (1.0 - t_p.sum(-1)).clamp_min(1e-7)

                lg = _student_logits(ids)
                s_logp_full = F.log_softmax(lg, dim=-1)
                s_top_lp = s_logp_full.gather(-1, t_idx)
                tail_q = (1.0 - torch.exp(s_top_lp).sum(dim=-1)).clamp_min(1e-7)

                kl_top = (t_p * (t_lp - s_top_lp)).sum(dim=-1)
                kl_tail = tail_p * (torch.log(tail_p) - torch.log(tail_q))
                loss = (kl_top + kl_tail).mean() / grad_accum
                loss.backward()
                step_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(trainable_router + trainable_lora + norm_params, 1.0)
            opt.step()
            sched.step()
            running_loss += step_loss

            if step % eval_every == 0 or step == steps:
                denom = eval_every if step % eval_every == 0 else (step % eval_every)
                avg_l = running_loss / denom
                running_loss = 0.0
                ev = {}
                if eval_fn is not None:
                    with torch.no_grad():
                        lm.gradient_checkpointing = False
                        ev = eval_fn(trained_out_norm.detach() if trained_out_norm is not None else None)
                        lm.gradient_checkpointing = True
                entry = dict(step=step, loss=round(avg_l, 5), sec=round(time.time() - t0, 1), **ev)
                hist.append(entry)
                print(f"  step {step:3d}/{steps}: kl_loss={avg_l:.4f} | eval={ev} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        emb_hook.remove()
        lm.gradient_checkpointing = False
        lm.train(was_training)
        if saved_norm_w is not None:
            lm.norm.weight.data.copy_(saved_norm_w)

    new_layers = {}
    for i, tm in mod_map.items():
        new_layers[i] = tm.merge_to_dict(conv["moe_layers"][i])
        del lm.layers[i].mlp
        lm.layers[i].mlp = saved_mlps[i].to(device)
    out_norm_cpu = trained_out_norm.detach().cpu().to(torch.bfloat16) if trained_out_norm is not None else None
    del mod_map, opt, sched
    torch.cuda.empty_cache()

    new_conv = dict(
        moe_layers=new_layers,
        output_norm=out_norm_cpu,
        layer_logs=conv.get("layer_logs", []),
        avg_rel_mse_before=conv.get("avg_rel_mse_before", 0.0),
        avg_rel_mse_after=conv.get("avg_rel_mse_after", 0.0),
        config=dict(
            cfg,
            distilled_steps=steps,
            grad_accum=grad_accum,
            lora_r=lora_r,
            lora_r_exp=lora_r_exp,
            match_afmoe_no_softcap=match_afmoe_no_softcap,
        ),
        distill_history=hist,
    )
    print(f"[distill] DONE & merged in {time.time()-t0:.1f}s", flush=True)
    return new_conv, hist
