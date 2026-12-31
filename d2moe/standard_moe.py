"""D2MoE -> Standard Native MoE converter targeting unmodified llama.cpp / LM Studio / Ollama / vLLM / SGLang / Transformers.

Supports two 100% native MoE architectures with zero engine forks:
  1. `afmoe` (`AfmoeForCausalLM`): exact structural match for Muse-Glimmer-1.5-30B (also works on any SwiGLU CausalLM)
     - Sigmoid routing with optional top-k normalization (`route_norm=True` matches BOTH unmodified
       `transformers >= 5.x` AND `llama.cpp/src/models/afmoe.cpp` bit-for-bit!) and `route_scale`.
     - Shared expert + leading dense layers + routed experts + `expert_bias`.
  2. `qwen3_moe` (`Qwen3MoeForCausalLM`): universal target for standard dense models (Qwen3/Llama/SmolLM2),
     natively supported in Strata, llama.cpp, LM Studio, Ollama, vLLM, SGLang, and HF Transformers.
     - Softmax routing, `norm_topk_prob=True`, `n_shared=0`, `num_dense_layers=0`.

Three progressive quality stages (all zero extra inference params):
  - Stage 3A: Core selection -> clustering (with optional linear-routability features & router-aware EM)
              -> target-matched router initialization -> held-out-validated Ridge refit.
  - Stage 3B: Joint (W_router, expert_bias) STE optimization with marginal-gain oracle + differentiable
              selection loss (fixing the zero-gradient expert_bias bug) + block-coordinate Ridge refit
              + optional sequential calibration / residual healing.
  - Stage 3C: End-to-end top-k + tail-bucket KL/JSD distillation polish with warmup+cosine LR,
              per-neuron output scales, mergeable LoRA (shared + per-expert), and optional hidden-state alignment.
"""
from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import balanced_kmeans


# ---------------------------------------------------------------------------
# Model-agnostic accessors (Muse-Glimmer + Qwen3/Llama/SmolLM2, CPU + CUDA)
# ---------------------------------------------------------------------------

def _get_decoder(model):
    m = getattr(model, "model", model)
    return m.language_model if hasattr(m, "language_model") else m


def _get_text_config(model):
    cfg = model.config
    return cfg.text_config if hasattr(cfg, "text_config") else cfg


def _get_pre_ffn_norm(layer):
    if hasattr(layer, "pre_feedforward_layernorm"):
        return layer.pre_feedforward_layernorm
    return layer.post_attention_layernorm


def _get_post_ffn_norm(layer):
    return getattr(layer, "post_feedforward_layernorm", None)


def _has_muse_softcap(model) -> bool:
    tc = _get_text_config(model)
    return getattr(tc, "output_multiplier", None) is not None and getattr(tc, "final_logit_softcapping", None) is not None


def _empty_cache(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _infer_dtype(model, device: str) -> torch.dtype:
    try:
        return next(model.parameters()).dtype
    except StopIteration:
        return torch.bfloat16 if str(device).startswith("cuda") else torch.float32


def _safe_attn_forward(lm, layer_mod, layer_idx: int, hs: torch.Tensor, attn_out_fn=None):
    """Run one decoder layer's pre-FFN residual stream cleanly for both Muse-Glimmer and standard CausalLMs."""
    _, T_s, _ = hs.shape
    device = hs.device
    pos_ids = torch.arange(T_s, device=device).unsqueeze(0)
    is_dual_norm = hasattr(layer_mod, "post_attention_layernorm") and hasattr(layer_mod, "pre_feedforward_layernorm")
    layer_types = getattr(lm.config, "layer_types", None)
    if is_dual_norm and layer_types is not None and layer_idx < len(layer_types):
        pe = lm.rotary_emb(hs, pos_ids) if layer_types[layer_idx] == "sliding_attention" else None
    elif hasattr(lm, "rotary_emb"):
        pe = lm.rotary_emb(hs, pos_ids)
    else:
        pe = None

    res = hs
    ha = layer_mod.input_layernorm(hs)
    mask = None
    if T_s > 1 and not is_dual_norm:
        mask = torch.full((T_s, T_s), torch.finfo(ha.dtype).min, device=device, dtype=ha.dtype).triu_(1)
        mask = mask[None, None, :, :]
    sa_out = layer_mod.self_attn(hidden_states=ha, attention_mask=mask, position_embeddings=pe)
    ha = sa_out[0] if isinstance(sa_out, tuple) else sa_out

    if hasattr(layer_mod, "post_attention_layernorm") and hasattr(layer_mod, "pre_feedforward_layernorm"):
        # Muse-Glimmer dual-norm block
        ha = layer_mod.post_attention_layernorm(ha)
        hs_mid = res + ha
        xf_in = layer_mod.pre_feedforward_layernorm(hs_mid)
    else:
        # Standard Qwen3 / Llama / SmolLM2 block
        hs_mid = res + ha
        xf_in = layer_mod.post_attention_layernorm(hs_mid)

    if attn_out_fn is None:
        return hs_mid, xf_in
    yf = attn_out_fn(xf_in)
    post_ffn = _get_post_ffn_norm(layer_mod)
    if post_ffn is not None:
        yf = post_ffn(yf)
    return hs_mid + yf


# ---------------------------------------------------------------------------
# Exact native routing math (matches llama.cpp afmoe/qwen3moe & transformers)
# ---------------------------------------------------------------------------

def compute_routing_weights(
    logits: torch.Tensor,
    exp_probs_b: torch.Tensor | None,
    k: int,
    route_scale: float = 1.0,
    score_func: str = "sigmoid",
    route_norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (scores, selected_experts, selected_weights) in float32.

    Matches:
      - `afmoe` (`score_func="sigmoid", route_norm=True`): exact match for unmodified
        `transformers >= 5.x` (`AfmoeForCausalLM`) AND `llama.cpp/src/models/afmoe.cpp`!
      - `afmoe` (`score_func="sigmoid", route_norm=False`): exact match for `llama.cpp` `afmoe.cpp`
        with `route_norm=False` (note: `transformers 5.x` always normalizes!).
      - `qwen3_moe` (`score_func="softmax", route_norm=True`): exact match for unmodified
        `transformers`, `llama.cpp/src/models/qwen3moe.cpp`, `Strata`, `vLLM`, `SGLang`.
    """
    lf = logits.float()
    if score_func == "softmax":
        scores = F.softmax(lf, dim=-1)
    else:
        scores = torch.sigmoid(lf)

    sel_scores = scores + exp_probs_b.float() if (exp_probs_b is not None and score_func == "sigmoid") else scores
    sel = sel_scores.topk(k, dim=-1).indices
    wts = scores.gather(-1, sel)
    if route_norm:
        wts = wts / (wts.sum(dim=-1, keepdim=True) + 1e-20)
    if route_scale != 1.0:
        wts = wts * float(route_scale)
    return scores, sel, wts


def afmoe_forward_layer(
    x: torch.Tensor,
    gate_sh: torch.Tensor | None,
    up_sh: torch.Tensor | None,
    down_sh: torch.Tensor | None,
    gate_exps: torch.Tensor,
    up_exps: torch.Tensor,
    down_exps: torch.Tensor,
    W_router: torch.Tensor,
    exp_probs_b: torch.Tensor | None,
    k: int,
    route_scale: float = 2.0,
    score_func: str = "sigmoid",
    route_norm: bool = False,
) -> torch.Tensor:
    """Exact native MoE layer forward (`afmoe` or `qwen3_moe`)."""
    orig_shape = x.shape
    w_dtype = gate_exps.dtype
    x2 = x.reshape(-1, orig_shape[-1]).to(w_dtype)
    T, H = x2.shape
    E, d_exp, _ = gate_exps.shape

    if gate_sh is not None and gate_sh.shape[0] > 0:
        a_sh = F.silu(x2 @ gate_sh.T) * (x2 @ up_sh.T)
        y = (a_sh @ down_sh.T).float()
    else:
        y = torch.zeros((T, down_exps.shape[1]), device=x2.device, dtype=torch.float32)

    logits = x2.float() @ W_router.float().T
    _, sel, wts = compute_routing_weights(logits, exp_probs_b, k, route_scale, score_func, route_norm)

    for e in range(E):
        mask = sel == e
        if not mask.any():
            continue
        ti, ki = mask.nonzero(as_tuple=True)
        xe = x2[ti]
        ae = F.silu(xe @ gate_exps[e].T) * (xe @ up_exps[e].T)
        ye = (ae @ down_exps[e].T).float()
        y.index_add_(0, ti, ye * wts[ti, ki, None])

    return y.to(x.dtype).reshape(orig_shape)


# ---------------------------------------------------------------------------
# Balanced clustering & router-aware EM neuron assignment
# ---------------------------------------------------------------------------

def balanced_kmeans_weighted(
    X: torch.Tensor,
    k: int,
    size: int,
    weights: torch.Tensor | None = None,
    iters: int = 12,
    seed: int = 0,
) -> torch.Tensor:
    """Spherical k-means with exact cluster sizes and optional neuron-energy weights."""
    if weights is None:
        return balanced_kmeans(X, k, size, iters=iters, seed=seed)
    Xn = F.normalize(X, dim=1)
    w = weights.float().clamp_min(1e-8)
    g = torch.Generator().manual_seed(seed)
    # Energy-biased first center (deterministic from seed)
    p0 = (w / w.sum()).cpu()
    c0 = int(torch.multinomial(p0, 1, generator=g).item())
    cent = Xn[c0 : c0 + 1]
    best = Xn @ cent[0]
    for _ in range(k - 1):
        # Farthest weighted point initialization
        score = (1.0 - best).clamp_min(0.0) * w
        far = int(score.argmax().item())
        cent = torch.cat([cent, Xn[far : far + 1]])
        best = torch.maximum(best, Xn @ Xn[far])
    lab = torch.full((len(Xn),), -1, dtype=torch.long, device=Xn.device)
    for _ in range(iters):
        sim = Xn @ cent.T
        lab.fill_(-1)
        cap = torch.full((k,), size, dtype=torch.long, device=Xn.device)
        rest = torch.arange(len(Xn), device=Xn.device)
        while len(rest):
            s = sim[rest].masked_fill(cap[None] == 0, -1e9)
            if (cap > 0).sum() == 1:
                lab[rest] = cap.argmax()
                break
            top = s.topk(2, 1)
            want, margin = top.indices[:, 0], (top.values[:, 0] - top.values[:, 1]) * w[rest]
            order = margin.argsort(descending=True)
            key = want[order]
            stable = key.argsort(stable=True)
            grouped = order[stable]
            gkey = want[grouped]
            first = torch.searchsorted(gkey, torch.arange(k, device=Xn.device))
            rank = torch.arange(len(gkey), device=Xn.device) - first[gkey]
            take = rank < cap[gkey]
            lab[rest[grouped[take]]] = gkey[take]
            cap -= torch.bincount(gkey[take], minlength=k)
            rest = rest[lab[rest] < 0]
        Xw = Xn * w[:, None]
        cent = torch.zeros_like(cent).index_add_(0, lab, Xw)
        cent = F.normalize(cent, dim=1)
    return lab


def balanced_assign_from_scores(C: torch.Tensor, size: int) -> torch.Tensor:
    """Assign each row j of capture matrix C (M, E) to a cluster e with exact capacity `size` maximizing sum C[j, e(j)]."""
    M, E = C.shape
    assert M == E * size
    lab = torch.full((M,), -1, dtype=torch.long, device=C.device)
    cap = torch.full((E,), size, dtype=torch.long, device=C.device)
    rest = torch.arange(M, device=C.device)
    while len(rest):
        s = C[rest].masked_fill(cap[None] == 0, -1e18)
        if (cap > 0).sum() == 1:
            lab[rest] = cap.argmax()
            break
        top = s.topk(2, 1)
        want, margin = top.indices[:, 0], top.values[:, 0] - top.values[:, 1]
        order = margin.argsort(descending=True)
        key = want[order]
        stable = key.argsort(stable=True)
        grouped = order[stable]
        gkey = want[grouped]
        first = torch.searchsorted(gkey, torch.arange(E, device=C.device))
        rank = torch.arange(len(gkey), device=C.device) - first[gkey]
        take = rank < cap[gkey]
        lab[rest[grouped[take]]] = gkey[take]
        cap -= torch.bincount(gkey[take], minlength=E)
        rest = rest[lab[rest] < 0]
    return lab


@torch.no_grad()
def compute_fisher_scores(
    model,
    calib_batches: list[torch.Tensor],
    max_tokens: int = 2048,
    device: str = "cpu",
) -> dict[int, torch.Tensor]:
    """Estimate per-neuron 1st-order KL/LM-loss Fisher importance E[(a_j * (grad_y L . d_j))^2] in one pass."""
    lm = _get_decoder(model)
    layers = lm.layers
    L = len(layers)
    sums = [torch.zeros(layers[i].mlp.down_proj.weight.shape[1], dtype=torch.float64, device=device) for i in range(L)]
    counts = [0] * L
    act_cache: dict[int, torch.Tensor] = {}

    def _make_fwd(li):
        def _hk(mod, args, out):
            if mod.down_proj.weight.shape[1] == sums[li].shape[0]:
                x = args[0]
                a = F.silu(mod.gate_proj(x)) * mod.up_proj(x)
                act_cache[li] = a.detach()
        return _hk

    def _make_bwd(li):
        def _hk(mod, grad_in, grad_out):
            if li not in act_cache or grad_out[0] is None:
                return
            a = act_cache.pop(li).reshape(-1, sums[li].shape[0]).float()
            gy = grad_out[0].reshape(-1, grad_out[0].shape[-1]).float()
            gd = (gy @ mod.down_proj.weight.float()) * a
            sums[li] += gd.pow(2).sum(dim=0).double()
            counts[li] += a.shape[0]
        return _hk

    fh = [layers[i].mlp.register_forward_hook(_make_fwd(i)) for i in range(L)]
    bh = [layers[i].mlp.register_full_backward_hook(_make_bwd(i)) for i in range(L)]

    seen = 0
    was_grad = torch.is_grad_enabled()
    try:
        with torch.enable_grad():
            for row in calib_batches:
                if seen >= max_tokens:
                    break
                take = min(row.shape[-1], max_tokens - seen, 512)
                ids = row[:take][None].to(device)
                if ids.shape[1] < 2:
                    continue
                out = model(input_ids=ids, use_cache=False)
                lg = out.logits[0, :-1].float()
                tgt = ids[0, 1:]
                loss = F.cross_entropy(lg, tgt)
                model.zero_grad(set_to_none=True)
                loss.backward()
                act_cache.clear()
                seen += take
    finally:
        for h in fh + bh:
            h.remove()
        model.zero_grad(set_to_none=True)
        for p in model.parameters():
            p.grad = None
        torch.set_grad_enabled(was_grad)

    return {i: (sums[i] / max(1, counts[i])).float().cpu() for i in range(L)}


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
    core_mode: str = "var",
    core_alpha: float = 0.5,
    cluster_mode: str = "abs_centered",
    energy_weighted: bool = False,
    routable_weight: float = 0.5,
    fisher_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition N neurons into `core_idx` (n_core,) and `exp_idx` (E, d_exp)."""
    dev = down_w.device
    N = gate_w.shape[0]
    n_core = n_shared * d_exp
    assert n_core + n_experts * d_exp == N, f"{n_core} + {n_experts}*{d_exp} != {N}"

    T = X_calib.shape[0]
    m = torch.zeros(N, device=dev, dtype=torch.float64)
    m_abs = torch.zeros(N, device=dev, dtype=torch.float64)
    sq = torch.zeros(N, device=dev, dtype=torch.float64)
    chunk = 1024
    for t0 in range(0, T, chunk):
        xc = X_calib[t0 : t0 + chunk].to(dev, dtype=gate_w.dtype)
        ac = (F.silu(xc @ gate_w.T) * (xc @ up_w.T)).double()
        m += ac.sum(0)
        m_abs += ac.abs().sum(0)
        sq += ac.pow(2).sum(0)
    m = (m / T).float()
    m_abs = (m_abs / T).float()
    e_sq = (sq / T).float().clamp_min(1e-12)
    var = (sq / T - m.double().pow(2)).clamp_min(0.0).float()
    dn = down_w.float().norm(dim=0)

    energy_unc = e_sq * dn.pow(2)
    if core_mode == "var":
        core_score = var * dn.pow(2)
    elif core_mode == "uncentered":
        core_score = energy_unc
    elif core_mode == "dense_core":
        core_score = m_abs.pow(2) * dn.pow(2)
    elif core_mode == "hybrid_dense":
        density = (m_abs.pow(2) / e_sq).clamp(0.0, 1.0)
        core_score = energy_unc * density.pow(core_alpha)
    elif core_mode == "fisher_core":
        if fisher_scores is not None:
            core_score = fisher_scores.to(dev, dtype=torch.float32)
        else:
            core_score = energy_unc
    else:
        raise ValueError(f"Unknown core_mode={core_mode!r}")

    if n_core > 0:
        core_idx = core_score.topk(n_core).indices.sort().values
        is_core = torch.zeros(N, dtype=torch.bool, device=dev)
        is_core[core_idx] = True
        rest = (~is_core).nonzero(as_tuple=False).squeeze(1)
    else:
        core_idx = torch.empty(0, dtype=torch.long, device=dev)
        rest = torch.arange(N, dtype=torch.long, device=dev)

    gen = torch.Generator().manual_seed(seed)
    n_samp = min(sample_tokens, T)
    pick = torch.randperm(T, generator=gen)[:n_samp]
    xs = X_calib[pick].to(dev, dtype=gate_w.dtype)
    prof_parts = []
    for t0 in range(0, n_samp, 512):
        xc = xs[t0 : t0 + 512]
        ac = (F.silu(xc @ gate_w.T) * (xc @ up_w.T)).float()
        prof_parts.append(ac[:, rest])
    act_rest = torch.cat(prof_parts, dim=0)  # (n_samp, M)

    if cluster_mode == "abs_centered":
        prof = (act_rest.T - m[rest, None]).abs() * dn[rest, None]
        prof = prof - prof.mean(dim=0, keepdim=True)
    elif cluster_mode == "abs":
        prof = act_rest.abs().T * dn[rest, None]
    elif cluster_mode == "energy":
        prof = act_rest.pow(2).T * dn[rest, None].pow(2)
    elif cluster_mode == "signed":
        prof = act_rest.T * dn[rest, None]
    elif cluster_mode == "hybrid_routable":
        # Combine activation co-occurrence profile with whitened linear-predictor direction
        p_act = F.normalize(act_rest.abs().T * dn[rest, None], dim=1)
        Xf = xs.float()
        H = Xf.shape[1]
        XtX = (Xf.T @ Xf) / max(1, n_samp)
        lam = 5e-2 * XtX.diagonal().mean().clamp_min(1e-6)
        XtX.diagonal().add_(lam)
        # Target = normalized token magnitude per neuron (M, n_samp) -> (H, M)
        tgt_mag = (act_rest.abs() * dn[rest][None, :])
        XtY = (Xf.T @ tgt_mag) / max(1, n_samp)
        W_lin = torch.linalg.solve(XtX, XtY).T  # (M, H)
        p_lin = F.normalize(W_lin, dim=1)
        rw = float(routable_weight)
        prof = torch.cat([p_act * math.sqrt(max(0.0, 1.0 - rw)), p_lin * math.sqrt(max(0.0, rw))], dim=1)
    else:
        raise ValueError(f"Unknown cluster_mode={cluster_mode!r}")

    w_clus = energy_unc[rest].sqrt() if energy_weighted else None
    lab = balanced_kmeans_weighted(prof, n_experts, d_exp, weights=w_clus, iters=kmeans_iters, seed=seed)
    order = lab.argsort(stable=True)
    exp_idx = rest[order].view(n_experts, d_exp).sort(dim=1).values
    return core_idx, exp_idx


# ---------------------------------------------------------------------------
# Router fitting & oracle computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_ridge_router(
    X: torch.Tensor,
    target_scores: torch.Tensor,
    k: int = 24,
    lam: float = 5e-2,
    gain: float = 1.5,
    score_func: str = "sigmoid",
    route_norm: bool = False,
    route_scale: float = 2.0,
    target_mode: str = "legacy",
    router_init: str = "ridge",
    bce_steps: int = 80,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit linear router (W_router, b_sel) against expert target scores (T, E).

    Modes:
      - `target_mode="legacy"`: original D2MoE +1/-1 target with `gain`.
      - `target_mode="matched"`: logit targets matched to (score_func, route_norm, route_scale)
        so active experts sit in the flat saturation region instead of overshooting at sigmoid'(0).
      - `router_init="bce"`: Ridge init followed by quick BCE/logistic polish on (W_router, b_sel).
    """
    dev = target_scores.device
    Xf = X.to(dev, dtype=torch.float32)
    T, E = target_scores.shape

    top_idx = target_scores.topk(k, dim=-1).indices
    Y_bin = torch.zeros((T, E), device=dev, dtype=torch.float32)
    Y_bin.scatter_(1, top_idx, 1.0)

    mu_y = target_scores.mean(dim=0, keepdim=True)
    sd_y = target_scores.std(dim=0, keepdim=True).clamp_min(1e-6)
    Yn = (target_scores - mu_y) / sd_y

    if target_mode == "legacy":
        Y_pm = Y_bin * 2.0 - 1.0
        Y_tgt = 0.7 * Y_pm + 0.3 * Yn.clamp(-3.0, 3.0)
        eff_gain = float(gain)
    elif target_mode == "matched":
        if score_func == "softmax":
            # Gentle logit separation keeps selected top-k weights near 1/k instead of collapsing
            Y_tgt = Y_bin * 0.7 - 0.35 + 0.08 * Yn.clamp(-3.0, 3.0)
            eff_gain = 1.0
        elif route_norm:
            # Normalized sigmoid: active experts want ~equal high probs; inactive strongly negative
            Y_tgt = Y_bin * 3.5 - 2.0 + 0.2 * Yn.clamp(-3.0, 3.0)
            eff_gain = 1.0
        else:
            # Unnormalized sigmoid * route_scale: target w = 1.0 -> p = 1 / route_scale
            p_pos = min(0.95, max(0.05, 1.0 / max(route_scale, 1.0)))
            z_pos = math.log(p_pos / (1.0 - p_pos))
            # If route_scale ~ 1.0, z_pos ~ +2.94; push inactive to -3.0
            z_pos = max(0.5, min(3.5, z_pos if route_scale <= 1.5 else 0.75))
            z_neg = -2.5
            Y_tgt = Y_bin * z_pos + (1.0 - Y_bin) * z_neg + 0.15 * Yn.clamp(-3.0, 3.0)
            eff_gain = 1.0
    else:
        raise ValueError(f"Unknown target_mode={target_mode!r}")

    XtX = Xf.T @ Xf
    reg = lam * XtX.diagonal().mean().clamp_min(1e-6)
    XtX.diagonal().add_(reg)
    XtY = Xf.T @ Y_tgt
    W_T = torch.linalg.solve(XtX, XtY)
    W_router = (W_T.T * eff_gain).contiguous()
    # Initial selection bias proportional to centered hit rate (gentle)
    hit_rate = Y_bin.mean(dim=0)
    if target_mode == "legacy":
        b_sel = ((mu_y.squeeze(0) - mu_y.mean()) / mu_y.std().clamp_min(1e-6) * 0.03).contiguous()
    else:
        b_sel = ((hit_rate - hit_rate.mean()) * 0.05).contiguous()

    if router_init == "bce" and score_func == "sigmoid":
        # Quick BCE polish with L2 reg toward Ridge solution
        with torch.enable_grad():
            Wp = nn.Parameter(W_router.clone())
            bp = nn.Parameter(b_sel.clone())
            opt = torch.optim.Adam([Wp, bp], lr=1e-2)
            # Soft target probabilities: 0.92 for top-k, 0.02 for others
            pos_w = torch.tensor(max(1.0, (E - k) / max(1, k) * 0.5), device=dev)
            bs = min(2048, T)
            for st in range(bce_steps):
                if bs < T:
                    idx = torch.randint(0, T, (bs,), device=dev)
                    xb, yb = Xf[idx], Y_bin[idx]
                else:
                    xb, yb = Xf, Y_bin
                logits = xb @ Wp.T
                loss = F.binary_cross_entropy_with_logits(logits + bp, yb, pos_weight=pos_w) + 1e-4 * Wp.pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            W_router = Wp.detach().contiguous()
            b_sel = bp.detach().contiguous()

    return W_router, b_sel


@torch.no_grad()
def _precompute_token_grams(
    R_tgt: torch.Tensor,
    Y_exps: torch.Tensor,
    chunk: int = 512,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute per-token Gram matrix G (T,E,E), cross-term c (T,E), and target energy r (T,).

    Satisfies exact identity: ||sum_e w_e Y_{t,e} - R_t||^2 == w^T G_t w - 2 w^T c_t + r_t.
    """
    T, E, H = Y_exps.shape
    dev = device if device is not None else R_tgt.device
    G = torch.empty((T, E, E), device=dev, dtype=torch.float32)
    c = torch.empty((T, E), device=dev, dtype=torch.float32)
    r = torch.empty((T,), device=dev, dtype=torch.float32)
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        yb = Y_exps[t0:t1].to(dev, dtype=torch.float32)
        rb = R_tgt[t0:t1].to(dev, dtype=torch.float32)
        G[t0:t1] = torch.bmm(yb, yb.transpose(1, 2))
        c[t0:t1] = torch.bmm(yb, rb.unsqueeze(-1)).squeeze(-1)
        r[t0:t1] = rb.pow(2).sum(dim=-1)
    return G, c, r


@torch.no_grad()
def compute_oracle_scores(
    R_tgt: torch.Tensor,
    Y_exps: torch.Tensor,
    oracle_mode: str = "norm",
    k: int = 12,
    G_pre: torch.Tensor | None = None,
    c_pre: torch.Tensor | None = None,
    chunk: int = 512,
) -> torch.Tensor:
    """Compute per-(token, expert) target scores (T, E) for router supervision.

    - `"norm"`: ||Y_{t,e}||_2 (original D2MoE heuristic).
    - `"marginal"`: true marginal MSE reduction `2 <R_t, Y_{t,e}> - ||Y_{t,e}||^2`.
    - `"omp"`: greedy iterative marginal-gain selection accounting for inter-expert correlations G_t[e,f].
    """
    T, E, H = Y_exps.shape
    dev = R_tgt.device
    if oracle_mode == "omp":
        if G_pre is None or c_pre is None:
            G_pre, c_pre, _ = _precompute_token_grams(R_tgt, Y_exps, chunk=chunk, device=dev)
        diag = G_pre.diagonal(dim1=-2, dim2=-1)  # (T, E)
        # Track residual dot product with each expert: c_rem[t, e] = <R_t - sum_{s in sel} Y_s, Y_e>
        c_rem = c_pre.clone()
        chosen = torch.zeros((T, E), device=dev, dtype=torch.bool)
        scores = torch.full((T, E), -1e9, device=dev, dtype=torch.float32)
        t_idx = torch.arange(T, device=dev)
        for step in range(min(k, E)):
            # Exact unit-weight marginal MSE drop for adding expert e to current residual
            gain = 2.0 * c_rem - diag
            gain_masked = gain.masked_fill(chosen, -1e18)
            pick = gain_masked.argmax(dim=-1)
            chosen[t_idx, pick] = True
            # Assign descending score preserving exact greedy selection rank
            scores[t_idx, pick] = float(k - step) + gain_masked[t_idx, pick].clamp_min(0.0) * 1e-3
            # Update residual cross-term: c_rem -= G[:, pick, :]
            c_rem = c_rem - G_pre[t_idx, pick, :]
        # Fill unselected experts with their remaining marginal gain shifted strictly below selected
        rem_gain = (2.0 * c_rem - diag)
        mx_rem = rem_gain.max(dim=-1, keepdim=True).values
        mn_rem = rem_gain.min(dim=-1, keepdim=True).values
        rem_norm = (rem_gain - mn_rem) / (mx_rem - mn_rem).clamp_min(1e-6) - 1.0
        scores = torch.where(chosen, scores, rem_norm)
        return scores

    scores = torch.empty((T, E), device=dev, dtype=torch.float32)
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        ye = Y_exps[t0:t1].to(dev, dtype=torch.float32)
        if oracle_mode == "norm":
            scores[t0:t1] = ye.norm(dim=-1)
        elif oracle_mode == "marginal":
            rt = R_tgt[t0:t1].to(dev, dtype=torch.float32).unsqueeze(1)  # (b, 1, H)
            dot = (ye * rt).sum(dim=-1)
            nrm2 = ye.pow(2).sum(dim=-1)
            scores[t0:t1] = 2.0 * dot - nrm2
        else:
            raise ValueError(f"Unknown oracle_mode={oracle_mode!r}")
    return scores



@torch.no_grad()
def _compute_routed_out(
    x: torch.Tensor,
    gate_exps: torch.Tensor,
    up_exps: torch.Tensor,
    down_exps: torch.Tensor,
    W_router: torch.Tensor,
    exp_probs_b: torch.Tensor | None,
    k: int,
    route_scale: float,
    score_func: str = "sigmoid",
    route_norm: bool = False,
) -> torch.Tensor:
    x2 = x.to(gate_exps.dtype)
    T = x2.shape[0]
    E = gate_exps.shape[0]
    y = torch.zeros((T, down_exps.shape[1]), device=x2.device, dtype=torch.float32)
    _, sel, wts = compute_routing_weights(x2.float() @ W_router.float().T, exp_probs_b, k, route_scale, score_func, route_norm)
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
    gate_sh: torch.Tensor | None,
    up_sh: torch.Tensor | None,
    gate_exps: torch.Tensor,
    up_exps: torch.Tensor,
    W_router: torch.Tensor,
    exp_probs_b: torch.Tensor | None,
    k: int,
    route_scale: float = 2.0,
    score_func: str = "sigmoid",
    route_norm: bool = False,
) -> torch.Tensor:
    dev = gate_exps.device
    Xf = X.to(dev, dtype=gate_exps.dtype)
    T = Xf.shape[0]
    E, d_exp, _ = gate_exps.shape
    n_core = gate_sh.shape[0] if gate_sh is not None else 0
    N = n_core + E * d_exp
    A = torch.zeros((T, N), device=dev, dtype=torch.float32)
    if n_core > 0:
        A[:, :n_core] = (F.silu(Xf @ gate_sh.T) * (Xf @ up_sh.T)).float()
    _, sel, wts = compute_routing_weights(Xf.float() @ W_router.float().T, exp_probs_b, k, route_scale, score_func, route_norm)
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


# ---------------------------------------------------------------------------
# Held-out-validated down_proj Ridge compensation (shared / scale / block / all)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _solve_ridge_shrunk(G: torch.Tensor, B: torch.Tensor, D_orig: torch.Tensor, val_a, val_y, lams, ye_val: float):
    """Find best lam shrinking D toward D_orig on held-out (val_a, val_y)."""
    dev = D_orig.device
    se_orig = 0.0
    for ac, yc in zip(val_a, val_y):
        se_orig += (yc.to(dev) - ac.to(dev) @ D_orig.T).pow(2).sum().item()
    best_se = se_orig
    best_lam = -1.0
    best_D = D_orig
    diag_mean = G.diagonal().mean().clamp_min(1e-6)
    n = G.shape[0]
    eye = torch.eye(n, device=dev, dtype=torch.float32)
    for lam_rel in lams:
        lam = lam_rel * diag_mean
        try:
            L = torch.linalg.cholesky(G + lam * eye)
            D_cand = torch.cholesky_solve((B + lam * D_orig).T, L).T
        except RuntimeError:
            continue
        se = 0.0
        for ac, yc in zip(val_a, val_y):
            se += (yc.to(dev) - ac.to(dev) @ D_cand.T).pow(2).sum().item()
        if se < best_se:
            best_se = se
            best_lam = lam_rel
            best_D = D_cand
    return best_D, se_orig / max(ye_val, 1e-12), best_se / max(ye_val, 1e-12), best_lam


@torch.no_grad()
def ridge_refit_down(
    X_in: torch.Tensor,
    Y_tgt: torch.Tensor,
    gate_sh: torch.Tensor | None,
    up_sh: torch.Tensor | None,
    down_sh_orig: torch.Tensor | None,
    gate_exps: torch.Tensor,
    up_exps: torch.Tensor,
    down_exps_orig: torch.Tensor,
    W_router: torch.Tensor,
    exp_probs_b: torch.Tensor | None,
    k: int,
    route_scale: float = 2.0,
    score_func: str = "sigmoid",
    route_norm: bool = False,
    refit_mode: str = "shared_only",
    block_iters: int = 2,
    val_frac: float = 0.15,
    chunk: int = 1024,
) -> tuple[torch.Tensor | None, torch.Tensor, float, float, float]:
    """Held-out-validated closed-form Ridge refit shrinking toward original dense columns.

    Modes:
      - `"shared_only"`: solves only `D_sh` (exact original D2MoE behavior).
      - `"shared_plus_scale"`: solves `D_sh` + per-expert scalar gains `alpha_e` folded into `down_exps[e]`.
      - `"block_all"`: block-coordinate Ridge alternating `D_sh` (`n_core x n_core`) and each expert
        `D_exps[e]` (`d_exp x d_exp` on active tokens for expert `e`), with per-block held-out shrinkage!
        Memory-tiny even at Muse-30B scale.
      - `"all"`: full joint Ridge on `[D_sh, D_exps]` (upper bound on small models).
    """
    dev = down_exps_orig.device
    T = X_in.shape[0]
    n_val = max(512, min(4096, int(T * val_frac)))
    n_tr = T - n_val
    H = down_exps_orig.shape[1]
    E, d_exp, _ = gate_exps.shape
    n_core = down_sh_orig.shape[1] if down_sh_orig is not None else 0
    w_dtype = gate_exps.dtype

    if refit_mode == "shared_only":
        if n_core == 0 or down_sh_orig is None:
            return down_sh_orig, down_exps_orig, 0.0, 0.0, -1.0
        G = torch.zeros((n_core, n_core), device=dev, dtype=torch.float32)
        B = torch.zeros((H, n_core), device=dev, dtype=torch.float32)
        D_orig = down_sh_orig.float()
        for t0 in range(0, n_tr, chunk):
            t1 = min(n_tr, t0 + chunk)
            xc = X_in[t0:t1].to(dev, dtype=w_dtype)
            yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
            a_sh = (F.silu(xc @ gate_sh.T) * (xc @ up_sh.T)).float()
            y_rt = _compute_routed_out(xc, gate_exps, up_exps, down_exps_orig, W_router, exp_probs_b, k, route_scale, score_func, route_norm)
            res = yc - y_rt
            G.addmm_(a_sh.T, a_sh)
            B.addmm_(res.T, a_sh)

        val_a, val_res = [], []
        ye_val = 0.0
        for t0 in range(n_tr, T, chunk):
            t1 = min(T, t0 + chunk)
            xc = X_in[t0:t1].to(dev, dtype=w_dtype)
            yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
            a_sh = (F.silu(xc @ gate_sh.T) * (xc @ up_sh.T)).float()
            y_rt = _compute_routed_out(xc, gate_exps, up_exps, down_exps_orig, W_router, exp_probs_b, k, route_scale, score_func, route_norm)
            val_a.append(a_sh.cpu())
            val_res.append((yc - y_rt).cpu())
            ye_val += yc.pow(2).sum().item()

        best_D, rb, ra, bl = _solve_ridge_shrunk(G, B, D_orig, val_a, val_res, (0.01, 0.05, 0.2, 0.5, 1.0, 2.0), ye_val)
        return best_D.to(down_sh_orig.dtype).contiguous(), down_exps_orig, rb, ra, bl

    if refit_mode == "shared_plus_scale":
        # Solve per-expert scalar gains alpha_e (shrunk toward 1.0) jointly with D_sh if present
        d_sh_cur = down_sh_orig.float().clone() if (n_core > 0 and down_sh_orig is not None) else None
        d_ex_cur = down_exps_orig.float().clone()
        ye_val = 0.0
        for t0 in range(n_tr, T, chunk):
            ye_val += Y_tgt[t0 : min(T, t0 + chunk)].to(dev, dtype=torch.float32).pow(2).sum().item()

        def _eval_mse(dsh, dex):
            se = 0.0
            for t0 in range(n_tr, T, chunk):
                t1 = min(T, t0 + chunk)
                xc = X_in[t0:t1].to(dev, dtype=w_dtype)
                yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
                yp = afmoe_forward_layer(xc, gate_sh, up_sh, dsh.to(w_dtype) if dsh is not None else None,
                                         gate_exps, up_exps, dex.to(w_dtype), W_router, exp_probs_b, k, route_scale, score_func, route_norm).float()
                se += (yc - yp).pow(2).sum().item()
            return se / max(ye_val, 1e-12)

        rel_before = _eval_mse(d_sh_cur, d_ex_cur)
        # Fit scalar gains alpha_e on train tokens via tiny E x E normal equation
        G_sc = torch.zeros((E, E), device=dev, dtype=torch.float32)
        b_sc = torch.zeros((E,), device=dev, dtype=torch.float32)
        for t0 in range(0, n_tr, chunk):
            t1 = min(n_tr, t0 + chunk)
            xc = X_in[t0:t1].to(dev, dtype=w_dtype)
            yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
            if n_core > 0 and d_sh_cur is not None:
                a_sh = (F.silu(xc @ gate_sh.T) * (xc @ up_sh.T)).float()
                rc = yc - a_sh @ d_sh_cur.T
            else:
                rc = yc
            _, sel, wts = compute_routing_weights(xc.float() @ W_router.float().T, exp_probs_b, k, route_scale, score_func, route_norm)
            F_mat = torch.zeros((t1 - t0, E, H), device=dev, dtype=torch.float32)
            for e in range(E):
                mask = sel == e
                if not mask.any():
                    continue
                ti, ki = mask.nonzero(as_tuple=True)
                ae = F.silu(xc[ti] @ gate_exps[e].T) * (xc[ti] @ up_exps[e].T)
                F_mat[ti, e] = (ae.float() @ d_ex_cur[e].T) * wts[ti, ki, None]
            # Accumulate Gram <F_e, F_e'> and <F_e, rc>
            G_sc += torch.einsum("teh,tfh->ef", F_mat, F_mat)
            b_sc += torch.einsum("teh,th->e", F_mat, rc)
        ones = torch.ones((E,), device=dev, dtype=torch.float32)
        diag_sc = G_sc.diagonal().mean().clamp_min(1e-6)
        best_a = ones
        best_mse = rel_before
        best_lam = -1.0
        for lam_rel in (0.01, 0.05, 0.2, 0.5, 1.0, 2.0):
            lam = lam_rel * diag_sc
            Gm = G_sc.clone()
            Gm.diagonal().add_(lam)
            a_cand = torch.linalg.solve(Gm, b_sc + lam * ones).clamp(0.25, 4.0)
            mse_c = _eval_mse(d_sh_cur, d_ex_cur * a_cand[:, None, None])
            if mse_c < best_mse:
                best_mse = mse_c
                best_a = a_cand
                best_lam = lam_rel
        d_ex_cur = d_ex_cur * best_a[:, None, None]

        # Then refit D_sh on remaining residual
        if n_core > 0 and d_sh_cur is not None:
            d_sh_n, _, _, ra_sh, lam_sh = ridge_refit_down(
                X_in, Y_tgt, gate_sh, up_sh, down_sh_orig, gate_exps, up_exps, d_ex_cur.to(down_exps_orig.dtype),
                W_router, exp_probs_b, k, route_scale, score_func, route_norm,
                refit_mode="shared_only", val_frac=val_frac, chunk=chunk,
            )
            if ra_sh < best_mse:
                d_sh_cur = d_sh_n.float()
                best_mse = ra_sh
                best_lam = lam_sh
        return (d_sh_cur.to(down_sh_orig.dtype).contiguous() if d_sh_cur is not None else None,
                d_ex_cur.to(down_exps_orig.dtype).contiguous(), rel_before, best_mse, best_lam)

    if refit_mode == "block_all":
        # Block-coordinate per-expert + shared Ridge with per-block held-out shrinkage validation!
        d_sh_orig_f = down_sh_orig.float() if (n_core > 0 and down_sh_orig is not None) else None
        d_ex_orig_f = down_exps_orig.float()
        d_sh_cur = d_sh_orig_f.clone() if d_sh_orig_f is not None else None
        d_ex_cur = d_ex_orig_f.clone()

        # Precompute routing masks + targets once for train/val
        sel_tr, wts_tr = [], []
        sel_va, wts_va = [], []
        y_tr_pred, y_va_pred = [], []
        ye_val = 0.0
        for t0 in range(0, n_tr, chunk):
            t1 = min(n_tr, t0 + chunk)
            xc = X_in[t0:t1].to(dev, dtype=w_dtype)
            _, s, w = compute_routing_weights(xc.float() @ W_router.float().T, exp_probs_b, k, route_scale, score_func, route_norm)
            sel_tr.append(s.cpu())
            wts_tr.append(w.cpu())
            yp = afmoe_forward_layer(xc, gate_sh, up_sh, d_sh_cur.to(w_dtype) if d_sh_cur is not None else None,
                                     gate_exps, up_exps, d_ex_cur.to(w_dtype), W_router, exp_probs_b, k, route_scale, score_func, route_norm).float()
            y_tr_pred.append(yp.cpu())
        se_init = 0.0
        for t0 in range(n_tr, T, chunk):
            t1 = min(T, t0 + chunk)
            xc = X_in[t0:t1].to(dev, dtype=w_dtype)
            yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
            _, s, w = compute_routing_weights(xc.float() @ W_router.float().T, exp_probs_b, k, route_scale, score_func, route_norm)
            sel_va.append(s.cpu())
            wts_va.append(w.cpu())
            yp = afmoe_forward_layer(xc, gate_sh, up_sh, d_sh_cur.to(w_dtype) if d_sh_cur is not None else None,
                                     gate_exps, up_exps, d_ex_cur.to(w_dtype), W_router, exp_probs_b, k, route_scale, score_func, route_norm).float()
            y_va_pred.append(yp.cpu())
            se_init += (yc - yp).pow(2).sum().item()
            ye_val += yc.pow(2).sum().item()

        rel_before = se_init / max(ye_val, 1e-12)
        best_lam = -1.0
        lams_sh = (0.05, 0.2, 0.5, 1.0, 2.0, 5.0)
        lams_ex = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
        eye_sh = torch.eye(n_core, device=dev, dtype=torch.float32) if n_core > 0 else None
        eye_ex = torch.eye(d_exp, device=dev, dtype=torch.float32)

        def _pre_sh_tr():
            G = torch.zeros((n_core, n_core), device=dev, dtype=torch.float32)
            B = torch.zeros((H, n_core), device=dev, dtype=torch.float32)
            for ci, t0 in enumerate(range(0, n_tr, chunk)):
                t1 = min(n_tr, t0 + chunk)
                xc = X_in[t0:t1].to(dev, dtype=w_dtype)
                yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
                a_sh = (F.silu(xc @ gate_sh.T) * (xc @ up_sh.T)).float()
                y_old = a_sh @ d_sh_cur.T
                res = yc - (y_tr_pred[ci].to(dev) - y_old)
                G.addmm_(a_sh.T, a_sh)
                B.addmm_(res.T, a_sh)
            return G, B

        for swp in range(max(1, block_iters)):
            # 1) Update shared expert
            if n_core > 0 and d_sh_cur is not None and d_sh_orig_f is not None:
                G, B = _pre_sh_tr()
                diag_m = G.diagonal().mean().clamp_min(1e-6)
                va_a, va_res = [], []
                se_cur = 0.0
                for ci, t0 in enumerate(range(n_tr, T, chunk)):
                    t1 = min(T, t0 + chunk)
                    xc = X_in[t0:t1].to(dev, dtype=w_dtype)
                    yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
                    a_sh = (F.silu(xc @ gate_sh.T) * (xc @ up_sh.T)).float()
                    y_old = a_sh @ d_sh_cur.T
                    res = yc - (y_va_pred[ci].to(dev) - y_old)
                    se_cur += (res - y_old).pow(2).sum().item()
                    va_a.append(a_sh.cpu())
                    va_res.append(res.cpu())
                b_se, b_D, b_l = se_cur, d_sh_cur, -1.0
                for lam_rel in lams_sh:
                    lam = lam_rel * diag_m
                    try:
                        L = torch.linalg.cholesky(G + lam * eye_sh)
                        Dc = torch.cholesky_solve((B + lam * d_sh_orig_f).T, L).T
                    except RuntimeError:
                        continue
                    se = sum((rc.to(dev) - ac.to(dev) @ Dc.T).pow(2).sum().item() for ac, rc in zip(va_a, va_res))
                    if se < b_se:
                        b_se, b_D, b_l = se, Dc, lam_rel
                if b_l >= 0:
                    delta_D = b_D - d_sh_cur
                    for ci, t0 in enumerate(range(0, n_tr, chunk)):
                        t1 = min(n_tr, t0 + chunk)
                        xc = X_in[t0:t1].to(dev, dtype=w_dtype)
                        a_sh = (F.silu(xc @ gate_sh.T) * (xc @ up_sh.T)).float()
                        y_tr_pred[ci] = (y_tr_pred[ci].to(dev) + a_sh @ delta_D.T).cpu()
                    for ci, (ac, _) in enumerate(zip(va_a, va_res)):
                        y_va_pred[ci] = (y_va_pred[ci].to(dev) + ac.to(dev) @ delta_D.T).cpu()
                    d_sh_cur = b_D
                    best_lam = b_l

            # 2) Update each routed expert block (d_exp x d_exp) on its active tokens
            for e in range(E):
                ge, ue = gate_exps[e], up_exps[e]
                de_cur, de_orig = d_ex_cur[e], d_ex_orig_f[e]
                G_e = torch.zeros((d_exp, d_exp), device=dev, dtype=torch.float32)
                B_e = torch.zeros((H, d_exp), device=dev, dtype=torch.float32)
                n_act_tr = 0
                tr_hits = []
                for ci, t0 in enumerate(range(0, n_tr, chunk)):
                    t1 = min(n_tr, t0 + chunk)
                    mask = sel_tr[ci] == e
                    if not mask.any():
                        continue
                    ti, ki = mask.nonzero(as_tuple=True)
                    xe = X_in[t0 + ti].to(dev, dtype=w_dtype)
                    we = wts_tr[ci][ti, ki].to(dev, dtype=torch.float32)
                    ae = (F.silu(xe @ ge.T) * (xe @ ue.T)).float() * we[:, None]
                    y_old = ae @ de_cur.T
                    yc = Y_tgt[t0 + ti].to(dev, dtype=torch.float32)
                    res = yc - (y_tr_pred[ci][ti].to(dev) - y_old)
                    G_e.addmm_(ae.T, ae)
                    B_e.addmm_(res.T, ae)
                    n_act_tr += int(ti.numel())
                    tr_hits.append((ci, ti, ae.cpu()))
                if n_act_tr < max(32, d_exp // 2):
                    continue

                va_hits = []
                se_cur = 0.0
                for ci, t0 in enumerate(range(n_tr, T, chunk)):
                    mask = sel_va[ci] == e
                    if not mask.any():
                        continue
                    ti, ki = mask.nonzero(as_tuple=True)
                    xe = X_in[t0 + ti].to(dev, dtype=w_dtype)
                    we = wts_va[ci][ti, ki].to(dev, dtype=torch.float32)
                    ae = (F.silu(xe @ ge.T) * (xe @ ue.T)).float() * we[:, None]
                    y_old = ae @ de_cur.T
                    yc = Y_tgt[t0 + ti].to(dev, dtype=torch.float32)
                    res = yc - (y_va_pred[ci][ti].to(dev) - y_old)
                    se_cur += (res - y_old).pow(2).sum().item()
                    va_hits.append((ci, ti, ae.cpu(), res.cpu()))
                if not va_hits:
                    continue

                diag_m = G_e.diagonal().mean().clamp_min(1e-6)
                b_se, b_D, b_l = se_cur, de_cur, -1.0
                for lam_rel in lams_ex:
                    lam = lam_rel * diag_m
                    try:
                        L = torch.linalg.cholesky(G_e + lam * eye_ex)
                        Dc = torch.cholesky_solve((B_e + lam * de_orig).T, L).T
                    except RuntimeError:
                        continue
                    se = sum((rc.to(dev) - ac.to(dev) @ Dc.T).pow(2).sum().item() for _, _, ac, rc in va_hits)
                    if se < b_se:
                        b_se, b_D, b_l = se, Dc, lam_rel
                if b_l >= 0:
                    delta_D = b_D - de_cur
                    for ci, ti, ac in tr_hits:
                        y_tr_pred[ci][ti] += (ac.to(dev) @ delta_D.T).cpu()
                    for ci, ti, ac, _ in va_hits:
                        y_va_pred[ci][ti] += (ac.to(dev) @ delta_D.T).cpu()
                    d_ex_cur[e] = b_D
                    best_lam = b_l

        se_after = 0.0
        for ci, t0 in enumerate(range(n_tr, T, chunk)):
            t1 = min(T, t0 + chunk)
            yc = Y_tgt[t0:t1].float()
            se_after += (yc - y_va_pred[ci]).pow(2).sum().item()
        rel_after = se_after / max(ye_val, 1e-12)
        return (d_sh_cur.to(down_sh_orig.dtype).contiguous() if d_sh_cur is not None else None,
                d_ex_cur.to(down_exps_orig.dtype).contiguous(), rel_before, rel_after, best_lam)

    # refit_mode == "all"
    N = n_core + E * d_exp
    d_ex_flat = down_exps_orig.permute(1, 0, 2).reshape(H, E * d_exp).float()
    D_orig = torch.cat([down_sh_orig.float(), d_ex_flat], dim=1) if (n_core > 0 and down_sh_orig is not None) else d_ex_flat
    G = torch.zeros((N, N), device=dev, dtype=torch.float32)
    B = torch.zeros((H, N), device=dev, dtype=torch.float32)
    for t0 in range(0, n_tr, chunk):
        t1 = min(n_tr, t0 + chunk)
        ac = compute_sparse_acts_all(X_in[t0:t1], gate_sh, up_sh, gate_exps, up_exps, W_router, exp_probs_b, k, route_scale, score_func, route_norm)
        yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
        G.addmm_(ac.T, ac)
        B.addmm_(yc.T, ac)

    val_a, val_y = [], []
    ye_val = 0.0
    for t0 in range(n_tr, T, chunk):
        t1 = min(T, t0 + chunk)
        ac = compute_sparse_acts_all(X_in[t0:t1], gate_sh, up_sh, gate_exps, up_exps, W_router, exp_probs_b, k, route_scale, score_func, route_norm)
        yc = Y_tgt[t0:t1].to(dev, dtype=torch.float32)
        ye_val += yc.pow(2).sum().item()
        val_a.append(ac.cpu())
        val_y.append(yc.cpu())

    best_D, rel_before, rel_after, best_lam = _solve_ridge_shrunk(G, B, D_orig, val_a, val_y, (0.2, 0.5, 1.0, 2.0, 5.0), ye_val)
    d_sh_b = best_D[:, :n_core].to(down_sh_orig.dtype).contiguous() if (n_core > 0 and down_sh_orig is not None) else None
    d_ex_b = best_D[:, n_core:].view(H, E, d_exp).permute(1, 0, 2).to(down_exps_orig.dtype).contiguous()
    return d_sh_b, d_ex_b, rel_before, rel_after, best_lam


# ---------------------------------------------------------------------------
# Stage 3B router STE optimization (with FIXED expert_bias gradients!)
# ---------------------------------------------------------------------------

def optimize_router_ste(
    X_in: torch.Tensor,
    Y_tgt: torch.Tensor,
    Y_sh: torch.Tensor | None,
    Y_exps: torch.Tensor,
    W_router_init: torch.Tensor,
    b_sel_init: torch.Tensor | None,
    k: int,
    route_scale: float = 2.0,
    score_func: str = "sigmoid",
    route_norm: bool = False,
    steps: int = 200,
    batch_size: int = 1024,
    lr: float = 2e-3,
    aux_rank_w: float = 0.05,
    oracle_mode: str = "norm",
    sel_loss_w: float = 0.0,
    ste_alpha: float = 0.05,
    lb_lr: float = 0.0,
    val_frac: float = 0.15,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimize (W_router, b_sel) using straight-through top-k routing matching native `afmoe`/`qwen3_moe`.

    Fixes the original `expert_bias` zero-gradient bug when `sel_loss_w > 0` (differentiable BCE loss
    on `scores + b_sel` vs oracle top-k mask gives direct gradients to BOTH `W_router` and `b_sel`).
    """
    dev = W_router_init.device
    W_r = nn.Parameter(W_router_init.float().clone())
    use_bias = score_func == "sigmoid" and b_sel_init is not None
    b_s = nn.Parameter(b_sel_init.float().clone()) if use_bias else torch.zeros(W_router_init.shape[0], device=dev)
    params = [W_r, b_s] if use_bias else [W_r]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    T, E, H = Y_exps.shape
    R_tgt = (Y_tgt.float() - Y_sh.float()) if Y_sh is not None else Y_tgt.float()

    # Exact E x E Gram quadratic form: ||sum_e w_e Y_e - R||^2 == w^T G w - 2 w^T c + r
    # Identical mathematically to explicit einsum("be,beh->bh"), 50-80x faster on CPU and tiny VRAM!
    G_all, c_all, r_all = _precompute_token_grams(R_tgt, Y_exps, chunk=512, device=dev)

    # Optional train/val split for early-best rollback
    n_val = max(256, int(T * val_frac)) if T >= 1024 else 0
    n_tr = T - n_val

    e_oracle = None
    y_bin_oracle = None
    if aux_rank_w > 0 or sel_loss_w > 0:
        e_raw = compute_oracle_scores(R_tgt, Y_exps, oracle_mode=oracle_mode, k=k, G_pre=G_all, c_pre=c_all)
        if aux_rank_w > 0:
            if oracle_mode == "norm":
                e_oracle = e_raw / e_raw.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
            else:
                mn = e_raw.min(dim=-1, keepdim=True).values
                mx = e_raw.max(dim=-1, keepdim=True).values
                e_oracle = (e_raw - mn) / (mx - mn).clamp_min(1e-6)
        if sel_loss_w > 0:
            top_o = e_raw.topk(k, dim=-1).indices
            y_bin_oracle = torch.zeros((T, E), device=dev, dtype=torch.float32)
            y_bin_oracle.scatter_(1, top_o, 1.0)

    @torch.no_grad()
    def _val_mse(Wr, bs_v):
        if n_val == 0:
            return 0.0
        xb = X_in[n_tr:T].to(dev, dtype=torch.float32)
        _, sel, wts = compute_routing_weights(xb @ Wr.T, bs_v if use_bias else None, k, route_scale, score_func, route_norm)
        w_full = torch.zeros((T - n_tr, E), device=dev, dtype=torch.float32)
        w_full.scatter_(1, sel, wts)
        Gw = torch.bmm(G_all[n_tr:T], w_full.unsqueeze(-1)).squeeze(-1)
        se = (w_full * Gw).sum(-1) - 2.0 * (w_full * c_all[n_tr:T]).sum(-1) + r_all[n_tr:T]
        return se.sum().item() / max(r_all[n_tr:T].sum().item(), 1e-12)

    best_val = _val_mse(W_r, b_s)
    best_W = W_r.detach().clone()
    best_b = b_s.detach().clone()

    target_load = k / float(E)
    ema_load = torch.full((E,), target_load, device=dev, dtype=torch.float32)
    g = torch.Generator(device="cpu").manual_seed(seed)
    pos_w = torch.tensor(max(1.0, (E - k) / max(1, k) * 0.5), device=dev)

    for st in range(1, steps + 1):
        idx = torch.randint(0, n_tr, (min(batch_size, n_tr),), generator=g)
        idx_d = idx.to(dev)
        xb = X_in[idx].to(dev, dtype=torch.float32)
        Gb = G_all[idx_d]
        cb = c_all[idx_d]
        rb = r_all[idx_d]

        logits = xb @ W_r.T
        if score_func == "softmax":
            probs = F.softmax(logits, dim=-1)
        else:
            probs = torch.sigmoid(logits)

        with torch.no_grad():
            sel_s = (probs + b_s) if use_bias else probs
            sel = sel_s.topk(k, dim=-1).indices
            mask = torch.zeros_like(probs)
            mask.scatter_(1, sel, 1.0)
            if lb_lr > 0 and use_bias:
                batch_load = mask.mean(dim=0)
                ema_load.mul_(0.9).add_(batch_load, alpha=0.1)

        if route_norm:
            p_sel = probs * mask
            w_hard = p_sel / (p_sel.sum(dim=-1, keepdim=True) + 1e-20) * float(route_scale)
            p_soft = probs / (probs.sum(dim=-1, keepdim=True) + 1e-20) * float(route_scale)
        else:
            w_hard = probs * mask * float(route_scale)
            p_soft = probs * float(route_scale)

        w_st = w_hard + (p_soft - p_soft.detach()) * float(ste_alpha)
        Gw = torch.bmm(Gb, w_st.unsqueeze(-1)).squeeze(-1)
        mse_tok = (w_st * Gw).sum(dim=-1) - 2.0 * (w_st * cb).sum(dim=-1) + rb
        loss = mse_tok.mean() / rb.mean().clamp_min(1e-6)

        if aux_rank_w > 0 and e_oracle is not None:
            loss = loss + aux_rank_w * F.mse_loss(probs, e_oracle[idx_d])

        if sel_loss_w > 0 and y_bin_oracle is not None:
            score_in = (probs + b_s) if use_bias else probs
            if use_bias:
                thr = score_in.detach().topk(k, dim=-1).values[:, -1:].clamp(0.05, 0.95)
                sel_loss = F.binary_cross_entropy_with_logits((score_in - thr) * 6.0, y_bin_oracle[idx_d], pos_weight=pos_w)
            else:
                sel_loss = F.binary_cross_entropy(probs.clamp(1e-6, 1.0 - 1e-6), y_bin_oracle[idx_d])
            loss = loss + sel_loss_w * sel_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if lb_lr > 0 and use_bias:
            with torch.no_grad():
                err = (target_load - ema_load).clamp(-target_load, target_load)
                b_s.add_(err * lb_lr)
                b_s.sub_(b_s.mean())

        if n_val > 0 and (st == steps or st % max(25, steps // 4) == 0):
            v = _val_mse(W_r, b_s)
            if v < best_val:
                best_val = v
                best_W = W_r.detach().clone()
                best_b = b_s.detach().clone()

    if n_val > 0:
        return best_W.contiguous(), best_b.contiguous()
    return W_r.detach().contiguous(), b_s.detach().contiguous()


# ---------------------------------------------------------------------------
# Full layer-by-layer conversion pipeline
# ---------------------------------------------------------------------------

@torch.no_grad()
def convert_model_to_afmoe(
    model,
    calib_batches: list[torch.Tensor],
    d_exp: int = 256,
    n_shared: int = 14,
    n_experts: int = 64,
    k: int = 24,
    num_dense_layers: int = 4,
    route_scale: float | None = None,
    score_func: str = "sigmoid",
    route_norm: bool = True,
    router_steps: int = 100,
    do_ridge_d: bool = True,
    refit_mode: str = "block_all",
    block_iters: int = 2,
    rounds: int = 1,
    sequential: bool = False,
    residual_heal: bool = False,
    max_calib_tokens: int = 28672,
    core_mode: str = "dense_core",
    core_alpha: float = 0.5,
    cluster_mode: str = "abs",
    energy_weighted: bool = False,
    routable_weight: float = 0.5,
    em_iters: int = 2,
    target_mode: str = "matched",
    router_init: str = "bce",
    oracle_mode: str = "norm",
    sel_loss_w: float = 0.2,
    aux_rank_w: float = 0.05,
    ste_alpha: float = 0.15,
    lb_lr: float = 0.0,
    router_lr: float = 2e-3,
    cached_ffn_io: dict[str, list[torch.Tensor]] | None = None,
    save_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Convert Muse-Glimmer OR standard dense CausalLM layer-by-layer into native MoE params."""
    t0 = time.time()
    if route_scale is None:
        route_scale = float(k) if route_norm else 2.0
    lm = _get_decoder(model)
    tc = _get_text_config(model)
    layers = lm.layers
    L = len(layers)
    H = int(tc.hidden_size)
    N = int(tc.intermediate_size)
    active_frac = (n_shared + k) * d_exp / N

    if verbose:
        print(
            f"[moe-conv] L={L} dense={num_dense_layers} d={d_exp} S={n_shared} E={n_experts} k={k} "
            f"act={active_frac:.3f} fn={score_func} norm={route_norm} rs={route_scale} "
            f"core={core_mode} clus={cluster_mode} em={em_iters} oracle={oracle_mode} "
            f"refit={refit_mode} seq={sequential} heal={residual_heal}",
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

    # Optional Fisher importance pass for core selection
    fisher_map = None
    if core_mode == "fisher_core":
        fisher_map = compute_fisher_scores(model, x_buf, max_tokens=min(2048, n_seen), device=device)

    moe_layers: dict[int, dict[str, torch.Tensor]] = {}
    layer_logs: list[dict[str, Any]] = []
    ffn_inputs: list[list[torch.Tensor]] = [[] for _ in range(L)]
    ffn_outputs: list[list[torch.Tensor]] = [[] for _ in range(L)]
    dense_hs_out: list[list[torch.Tensor]] = [[] for _ in range(L)] if (sequential and residual_heal) else []

    use_cache_io = (
        cached_ffn_io is not None
        and not (sequential and residual_heal)
        and len(cached_ffn_io.get("X", [])) == L
        and len(cached_ffn_io.get("Y", [])) == L
    )
    if use_cache_io:
        for li in range(num_dense_layers, L):
            ffn_inputs[li].append(cached_ffn_io["X"][li][:n_seen])
            ffn_outputs[li].append(cached_ffn_io["Y"][li][:n_seen])
    else:
        def _make_mlp_hook(li):
            def _hk(mod, args, out):
                if li >= num_dense_layers:
                    ffn_inputs[li].append(args[0].reshape(-1, H).to(torch.float16).cpu())
                    ffn_outputs[li].append(out.reshape(-1, H).to(torch.float16).cpu())
            return _hk

        def _make_layer_hook(li):
            def _hk(mod, args, out):
                if li >= num_dense_layers:
                    h = out[0] if isinstance(out, tuple) else out
                    dense_hs_out[li].append(h.detach().to(torch.float16).cpu())
            return _hk

        handles = [layers[i].mlp.register_forward_hook(_make_mlp_hook(i)) for i in range(L)]
        if sequential and residual_heal:
            handles += [layers[i].register_forward_hook(_make_layer_hook(i)) for i in range(L)]
        for row in x_buf:
            lm(input_ids=row[None].to(device), use_cache=False)
        for h in handles:
            h.remove()
        _empty_cache(device)

    seq_h_cache: list[torch.Tensor] | None = None
    if sequential and num_dense_layers < L:
        seq_h_cache = []
        hk0 = layers[num_dense_layers].register_forward_pre_hook(lambda m, a: seq_h_cache.append(a[0].detach().clone().cpu()))
        for row in x_buf:
            lm(input_ids=row[None].to(device), use_cache=False)
        hk0.remove()

    for i in range(num_dense_layers, L):
        lt0 = time.time()
        mlp = layers[i].mlp
        X_dense = torch.cat(ffn_inputs[i], dim=0)
        Y_dense = torch.cat(ffn_outputs[i], dim=0)
        ffn_inputs[i].clear()
        ffn_outputs[i].clear()

        Y_all = Y_dense
        if sequential and seq_h_cache is not None:
            layer_mod = layers[i]
            x_seq_list, hs_mid_list = [], []
            for h_cpu in seq_h_cache:
                hs_mid, xf_in = _safe_attn_forward(lm, layer_mod, i, h_cpu.to(device))
                x_seq_list.append(xf_in.reshape(-1, H).to(torch.float16).cpu())
                if residual_heal:
                    hs_mid_list.append(hs_mid.detach().to(torch.float16).cpu())
            X_all = torch.cat(x_seq_list, dim=0)
            if residual_heal and _get_post_ffn_norm(layer_mod) is None:
                # For standard pre-norm blocks: residual_target = dense_hs_out - hs_mid_moe
                d_out = torch.cat([t.reshape(-1, H) for t in dense_hs_out[i]], dim=0).float()
                m_mid = torch.cat([t.reshape(-1, H) for t in hs_mid_list], dim=0).float()
                Y_heal = d_out - m_mid
                # Safety guard: blend/accept only if residual isn't wildly larger than Y_dense
                if Y_heal.norm() <= Y_dense.float().norm() * 2.0:
                    Y_all = Y_heal.to(torch.float16)
                dense_hs_out[i].clear()
            elif residual_heal:
                dense_hs_out[i].clear()
        else:
            X_all = X_dense

        gw = mlp.gate_proj.weight.data.to(device)
        uw = mlp.up_proj.weight.data.to(device)
        dw = mlp.down_proj.weight.data.to(device)
        w_dtype = gw.dtype

        core_idx, exp_idx = partition_layer(
            gw, uw, dw, X_all, d_exp, n_shared, n_experts,
            sample_tokens=min(4096, X_all.shape[0]), seed=i,
            core_mode=core_mode, core_alpha=core_alpha,
            cluster_mode=cluster_mode, energy_weighted=energy_weighted,
            routable_weight=routable_weight,
            fisher_scores=(fisher_map[i] if fisher_map is not None else None),
        )

        # Helper to slice shared & expert tensors from (core_idx, exp_idx)
        def _slice_weights(c_idx, e_idx):
            if len(c_idx) > 0:
                g_sh, u_sh, d_sh = gw[c_idx].contiguous(), uw[c_idx].contiguous(), dw[:, c_idx].contiguous()
            else:
                g_sh = u_sh = d_sh = None
            flat = e_idx.reshape(-1)
            g_ex = gw[flat].view(n_experts, d_exp, H).contiguous()
            u_ex = uw[flat].view(n_experts, d_exp, H).contiguous()
            d_ex = dw[:, flat].view(H, n_experts, d_exp).permute(1, 0, 2).contiguous()
            return g_sh, u_sh, d_sh, g_ex, u_ex, d_ex

        T_r = min(X_all.shape[0], 6144)
        Xr = X_all[:T_r].to(device, dtype=w_dtype)
        Yr = Y_all[:T_r].to(device, dtype=torch.float32)

        # Optional Router-Aware EM neuron re-assignment!
        if em_iters > 0:
            is_core = torch.zeros(N, dtype=torch.bool, device=device)
            if len(core_idx) > 0:
                is_core[core_idx] = True
            rest = (~is_core).nonzero(as_tuple=False).squeeze(1)
            # Precompute neuron energy matrix (T_em, M) on CPU/GPU
            T_em = min(X_all.shape[0], 4096)
            Xe = X_all[:T_em].to(device, dtype=w_dtype)
            dn_r = dw[:, rest].float().norm(dim=0)
            E_tok_j = torch.empty((T_em, len(rest)), device=device, dtype=torch.float32)
            for t0c in range(0, T_em, 512):
                t1c = min(T_em, t0c + 512)
                ac = (F.silu(Xe[t0c:t1c] @ gw[rest].T) * (Xe[t0c:t1c] @ uw[rest].T)).float()
                E_tok_j[t0c:t1c] = (ac * dn_r[None, :]).pow(2)
            # Map rest indices back to local 0..M-1
            rest_pos = torch.full((N,), -1, dtype=torch.long, device=device)
            rest_pos[rest] = torch.arange(len(rest), device=device)
            for em_step in range(em_iters):
                _, _, _, g_ex, u_ex, d_ex = _slice_weights(core_idx, exp_idx)
                e_norms_em = torch.empty((T_em, n_experts), device=device, dtype=torch.float32)
                for e in range(n_experts):
                    ye = (F.silu(Xe @ g_ex[e].T) * (Xe @ u_ex[e].T)) @ d_ex[e].T
                    e_norms_em[:, e] = ye.float().norm(dim=-1)
                Wr_em, bs_em = fit_ridge_router(
                    Xe, e_norms_em, k=k, lam=5e-2, gain=1.5,
                    score_func=score_func, route_norm=route_norm, route_scale=route_scale,
                    target_mode=target_mode, router_init="ridge",
                )
                _, sel_em, _ = compute_routing_weights(
                    Xe.float() @ Wr_em.float().T, bs_em, k, route_scale, score_func, route_norm,
                )
                M_em = torch.zeros((T_em, n_experts), device=device, dtype=torch.float32)
                M_em.scatter_(1, sel_em, 1.0)
                # Capture matrix C[j, e] = sum_{t: e selected} E_tok_j[t, j]
                C_em = E_tok_j.T @ M_em  # (M, E)
                lab_new = balanced_assign_from_scores(C_em, d_exp)
                exp_idx = rest[lab_new.argsort(stable=True)].view(n_experts, d_exp).sort(dim=1).values

        gate_sh, up_sh, down_sh, gate_exps, up_exps, down_exps = _slice_weights(core_idx, exp_idx)

        Y_sh_r = ((F.silu(Xr @ gate_sh.T) * (Xr @ up_sh.T)) @ down_sh.T).to(torch.float16) if gate_sh is not None else None
        R_r = (Yr - Y_sh_r.float()) if Y_sh_r is not None else Yr
        est_gb = T_r * n_experts * H * 2 / 1e9
        Y_exps_r = None
        if router_steps > 0:
            y_dev = device if est_gb < 10.0 else "cpu"
            Y_exps_r = torch.empty((T_r, n_experts, H), device=y_dev, dtype=torch.float16)

        e_scores = torch.empty((T_r, n_experts), device=device, dtype=torch.float32)
        for e in range(n_experts):
            ye = (F.silu(Xr @ gate_exps[e].T) * (Xr @ up_exps[e].T)) @ down_exps[e].T
            yf = ye.float()
            if oracle_mode == "marginal":
                e_scores[:, e] = 2.0 * (yf * R_r).sum(dim=-1) - yf.pow(2).sum(dim=-1)
            elif oracle_mode != "omp":
                e_scores[:, e] = yf.norm(dim=-1)
            if Y_exps_r is not None:
                Y_exps_r[:, e, :] = ye.to(dtype=torch.float16, device=Y_exps_r.device)
        if oracle_mode == "omp" and Y_exps_r is not None:
            e_scores = compute_oracle_scores(R_r, Y_exps_r, oracle_mode="omp", k=k)

        W_r, b_s = fit_ridge_router(
            Xr, e_scores, k=k, lam=5e-2, gain=1.5,
            score_func=score_func, route_norm=route_norm, route_scale=route_scale,
            target_mode=target_mode, router_init=router_init,
        )

        rel_before = rel_after = math.nan
        best_lam = -1.0
        n_rounds = max(1, rounds)
        for rd in range(n_rounds):
            if router_steps > 0 and Y_exps_r is not None:
                if rd > 0:
                    Y_sh_r = ((F.silu(Xr @ gate_sh.T) * (Xr @ up_sh.T)) @ down_sh.T).to(torch.float16) if gate_sh is not None else None
                    for e in range(n_experts):
                        ae = F.silu(Xr @ gate_exps[e].T) * (Xr @ up_exps[e].T)
                        Y_exps_r[:, e, :] = (ae @ down_exps[e].T).to(dtype=torch.float16, device=Y_exps_r.device)
                with torch.enable_grad():
                    W_r, b_s = optimize_router_ste(
                        Xr, Yr, Y_sh_r, Y_exps_r, W_r, (b_s if score_func == "sigmoid" else None),
                        k=k, route_scale=route_scale, score_func=score_func, route_norm=route_norm,
                        steps=(router_steps if rd == 0 else max(80, router_steps // 2)),
                        batch_size=min(1024, T_r),
                        lr=(router_lr if rd == 0 else router_lr * 0.4),
                        aux_rank_w=(aux_rank_w if rd == 0 else aux_rank_w * 0.4),
                        oracle_mode=oracle_mode, sel_loss_w=sel_loss_w,
                        ste_alpha=ste_alpha, lb_lr=lb_lr, seed=i + rd * 1000,
                    )

            if do_ridge_d:
                ds_n, de_n, rb, ra, bl = ridge_refit_down(
                    X_all, Y_all, gate_sh, up_sh, down_sh, gate_exps, up_exps, down_exps,
                    W_r, (b_s if score_func == "sigmoid" else None),
                    k=k, route_scale=route_scale, score_func=score_func, route_norm=route_norm,
                    refit_mode=refit_mode, block_iters=block_iters,
                )
                if rd == 0:
                    rel_before = rb
                rel_after = ra
                best_lam = bl
                down_sh, down_exps = ds_n, de_n
            elif rd == 0:
                se = ye_tot = 0.0
                for t0c in range(0, min(2048, X_all.shape[0]), 512):
                    xc = X_all[t0c : t0c + 512].to(device, dtype=w_dtype)
                    yc = Y_all[t0c : t0c + 512].to(device, dtype=torch.float32)
                    yp = afmoe_forward_layer(
                        xc, gate_sh, up_sh, down_sh, gate_exps, up_exps, down_exps,
                        W_r, (b_s if score_func == "sigmoid" else None),
                        k, route_scale, score_func, route_norm,
                    ).float()
                    se += (yc - yp).pow(2).sum().item()
                    ye_tot += yc.pow(2).sum().item()
                rel_before = rel_after = se / max(ye_tot, 1e-12)

        if Y_exps_r is not None:
            del Y_exps_r

        if sequential and seq_h_cache is not None:
            layer_mod = layers[i]
            new_cache = []
            for h_cpu in seq_h_cache:
                hs_next = _safe_attn_forward(
                    lm, layer_mod, i, h_cpu.to(device),
                    attn_out_fn=lambda xf: afmoe_forward_layer(
                        xf, gate_sh, up_sh, down_sh, gate_exps, up_exps, down_exps,
                        W_r, (b_s if score_func == "sigmoid" else None),
                        k, route_scale, score_func, route_norm,
                    ),
                )
                new_cache.append(hs_next.detach().clone().cpu())
            seq_h_cache = new_cache

        entry: dict[str, torch.Tensor] = dict(
            gate_exps=gate_exps.cpu().to(save_dtype),
            up_exps=up_exps.cpu().to(save_dtype),
            down_exps=down_exps.cpu().to(save_dtype),
            router_w=W_r.cpu().to(save_dtype),
            expert_bias=(b_s.cpu().to(torch.float32) if score_func == "sigmoid" else torch.zeros(n_experts, dtype=torch.float32)),
            core_idx=core_idx.cpu(),
            exp_idx=exp_idx.cpu(),
        )
        if gate_sh is not None:
            entry["gate_sh"] = gate_sh.cpu().to(save_dtype)
            entry["up_sh"] = up_sh.cpu().to(save_dtype)
            entry["down_sh"] = down_sh.cpu().to(save_dtype)
        else:
            entry["gate_sh"] = torch.empty((0, H), dtype=save_dtype)
            entry["up_sh"] = torch.empty((0, H), dtype=save_dtype)
            entry["down_sh"] = torch.empty((H, 0), dtype=save_dtype)
        moe_layers[i] = entry

        layer_logs.append(dict(layer=i, val_mse_before=round(rel_before, 5), val_mse_after=round(rel_after, 5), lam=best_lam, sec=round(time.time() - lt0, 2)))
        if verbose and (i % 10 == 0 or i == L - 1):
            print(f"  L{i:02d}/{L-1}: val_mse {rel_before:.4f} -> {rel_after:.4f} (lam={best_lam}, {time.time()-lt0:.1f}s)", flush=True)
        del X_all, X_dense, Y_all, Y_dense, Xr, Yr, e_scores
        _empty_cache(device)

    avg_b = sum(r["val_mse_before"] for r in layer_logs) / max(1, len(layer_logs))
    avg_a = sum(r["val_mse_after"] for r in layer_logs) / max(1, len(layer_logs))
    if verbose:
        print(f"[moe-conv] DONE in {time.time()-t0:.1f}s | avg val_mse {avg_b:.4f} -> {avg_a:.4f}", flush=True)
    return dict(
        moe_layers=moe_layers,
        layer_logs=layer_logs,
        avg_rel_mse_before=avg_b,
        avg_rel_mse_after=avg_a,
        config=dict(
            d_exp=d_exp, n_shared=n_shared, n_experts=n_experts, k=k,
            num_dense_layers=num_dense_layers, route_scale=route_scale,
            score_func=score_func, route_norm=route_norm,
            router_steps=router_steps, rounds=n_rounds, do_ridge_d=do_ridge_d,
            refit_mode=refit_mode, block_iters=block_iters,
            sequential=sequential, residual_heal=residual_heal,
            core_mode=core_mode, core_alpha=core_alpha,
            cluster_mode=cluster_mode, energy_weighted=energy_weighted,
            routable_weight=routable_weight, em_iters=em_iters,
            target_mode=target_mode, router_init=router_init,
            oracle_mode=oracle_mode, sel_loss_w=sel_loss_w,
            aux_rank_w=aux_rank_w, ste_alpha=ste_alpha, lb_lr=lb_lr,
            active_frac=active_frac,
        ),
    )


class AfmoePatch:
    """Temporarily replace decoder MLP forwards with exact native MoE (`afmoe` or `qwen3_moe`) computation."""

    def __init__(self, lm, converted: dict[str, Any], device: str = "cuda", dtype: torch.dtype | None = None):
        self.lm = lm
        self.conv = converted
        self.device = device
        self.dtype = dtype
        self.cache: dict[int, dict[str, torch.Tensor]] = {}

    def __enter__(self):
        cfg = self.conv["config"]
        k = int(cfg["k"])
        rs = float(cfg["route_scale"])
        sf = str(cfg.get("score_func", "sigmoid"))
        rn = bool(cfg.get("route_norm", False))
        self._offloaded: list[int] = []
        try:
            if str(self.device).startswith("cuda"):
                for i in self.conv["moe_layers"]:
                    self.lm.layers[i].mlp.to("cpu")
                    self._offloaded.append(i)
                _empty_cache(self.device)
            for i, d in self.conv["moe_layers"].items():
                gd = {}
                for key, val in d.items():
                    if key in ("core_idx", "exp_idx"):
                        continue
                    if key == "expert_bias":
                        gd[key] = val.to(self.device, dtype=torch.float32)
                    elif self.dtype is not None and val.is_floating_point():
                        gd[key] = val.to(self.device, dtype=self.dtype)
                    else:
                        gd[key] = val.to(self.device)
                self.cache[i] = gd
                has_sh = gd["gate_sh"].shape[0] > 0

                def _make(gd=gd, has_sh=has_sh):
                    def _fwd(x):
                        return afmoe_forward_layer(
                            x,
                            gd["gate_sh"] if has_sh else None,
                            gd["up_sh"] if has_sh else None,
                            gd["down_sh"] if has_sh else None,
                            gd["gate_exps"], gd["up_exps"], gd["down_exps"],
                            gd["router_w"], gd["expert_bias"] if sf == "sigmoid" else None,
                            k=k, route_scale=rs, score_func=sf, route_norm=rn,
                        )
                    return _fwd

                self.lm.layers[i].mlp.forward = _make()
        except BaseException:
            for i in self.conv["moe_layers"]:
                self.lm.layers[i].mlp.__dict__.pop("forward", None)
            self.cache.clear()
            if str(self.device).startswith("cuda"):
                _empty_cache(self.device)
                for i in self._offloaded:
                    self.lm.layers[i].mlp.to(self.device)
            self._offloaded.clear()
            raise
        return self

    def __exit__(self, *args):
        for i in self.conv["moe_layers"]:
            self.lm.layers[i].mlp.__dict__.pop("forward", None)
        self.cache.clear()
        _empty_cache(self.device)
        if str(self.device).startswith("cuda"):
            for i in getattr(self, "_offloaded", []):
                self.lm.layers[i].mlp.to(self.device)
        if hasattr(self, "_offloaded"):
            self._offloaded.clear()


# ---------------------------------------------------------------------------
# Quality-first native `afmoe` presets for Muse-Glimmer-1.5-30B (N = 19968)
# Note: route_norm=True + route_scale=float(k) is 100% compatible with BOTH
# unmodified `transformers >= 5.x` AND `llama.cpp` AND `vLLM` / `SGLang`.
# ---------------------------------------------------------------------------
PRESET_Q51_256 = dict(num_dense_layers=4, d_exp=256, n_shared=22, n_experts=56, k=18, route_scale=18.0, route_norm=True, score_func="sigmoid")  # 28.2% core, 51.3% active
PRESET_F41_256 = dict(num_dense_layers=4, d_exp=256, n_shared=22, n_experts=56, k=10, route_scale=10.0, route_norm=True, score_func="sigmoid")  # 28.2% core, 41.0% active
PRESET_Q50_128 = dict(num_dense_layers=4, d_exp=128, n_shared=38, n_experts=118, k=40, route_scale=40.0, route_norm=True, score_func="sigmoid")  # 24.4% core, 50.0% active (E=118 <= 128, recommended!)
PRESET_F38_128 = dict(num_dense_layers=4, d_exp=128, n_shared=32, n_experts=124, k=26, route_scale=26.0, route_norm=True, score_func="sigmoid")  # 20.5% core, 37.2% active (E=124 <= 128, recommended fast!)
PRESET_Q51_256_UNNORM = dict(num_dense_layers=4, d_exp=256, n_shared=22, n_experts=56, k=18, route_scale=2.0, route_norm=False, score_func="sigmoid")  # legacy llama.cpp-only unnorm preset
PRESET_F41_256_UNNORM = dict(num_dense_layers=2, d_exp=256, n_shared=22, n_experts=56, k=10, route_scale=2.0, route_norm=False, score_func="sigmoid")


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
    ru_all = _safe_load("wikimedia/wikipedia", "20231101.ru", "train", "text", 400, 600) if max_ru > 0 else []
    code_all = _safe_load("Vezora/Tested-143k-Python-Alpaca", None, "train", ("instruction", "output"), 200, 600) if max_code > 0 else []
    math_tr = _safe_load("openai/gsm8k", "main", "train", ("question", "answer"), 120, 400) if max_math > 0 else []

    train_chunks = (
        _pack(en_tr, max_en)
        + (_pack(ru_all[:450], max_ru) if max_ru > 0 else [])
        + (_pack(code_all[:450], max_code) if max_code > 0 else [])
        + (_pack(math_tr, max_math) if max_math > 0 else [])
    )
    test_dict = {"en": _pack(en_te, 6)}
    if max_ru > 0:
        test_dict["ru"] = _pack(ru_all[500:560], 6)
    if max_code > 0:
        test_dict["code"] = _pack(code_all[500:560], 6)
    heldout_txt = "\n\n".join(en_te[:25] + ru_all[500:520] + code_all[500:520])
    print(
        f"[corpus] train={len(train_chunks)} ({len(train_chunks)*seq_len:,} tok) | "
        f"test={{{', '.join(f'{k}:{len(v)}' for k, v in test_dict.items())}}} | "
        f"heldout={len(heldout_txt):,} chars",
        flush=True,
    )
    return train_chunks, test_dict, heldout_txt


# ---------------------------------------------------------------------------
# Stage 3C: Fused trainable MoE layer & end-to-end distillation polish
# ---------------------------------------------------------------------------

class AfmoeTrainableMLP(nn.Module):
    """Fused vectorized native MoE layer (`afmoe` or `qwen3_moe`).

    All trainable fp32 parameters merge linearly back into exact standard tensors:
      - Full `router_w` (E, H) & `expert_bias` (E,) (for sigmoid)
      - Mergeable LoRA on `shared_expert`: `gate_sh`, `up_sh`, `down_sh` (when `n_shared > 0`)
      - Mergeable per-expert LoRA on `gate_exps`, `up_exps`, `down_exps` (rank `lora_r_exp`)
      - Per-expert scalar gain `exp_scale` (E,) and optional per-neuron output scales `s_sh`, `s_exp`
    """

    def __init__(
        self,
        d: dict[str, torch.Tensor],
        k: int,
        route_scale: float = 2.0,
        score_func: str = "sigmoid",
        route_norm: bool = False,
        lora_r: int = 64,
        lora_alpha: float = 64.0,
        lora_r_exp: int = 8,
        lora_alpha_exp: float = 8.0,
        ste_alpha: float = 0.15,
        learn_neuron_scale: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.k = int(k)
        self.route_scale = float(route_scale)
        self.score_func = str(score_func)
        self.route_norm = bool(route_norm)
        self.ste_alpha = float(ste_alpha)
        self.lora_r = int(lora_r)
        self.scaling = float(lora_alpha) / max(1, int(lora_r))
        self.lora_r_exp = int(lora_r_exp)
        self.scaling_exp = float(lora_alpha_exp) / max(1, int(lora_r_exp))
        self.learn_neuron_scale = bool(learn_neuron_scale)
        self.last_load: torch.Tensor | None = None
        self.last_probs: torch.Tensor | None = None

        E, d_exp, H = d["gate_exps"].shape
        n_core = d["down_sh"].shape[1] if "down_sh" in d else 0
        self.E = E
        self.d_exp = d_exp
        self.H = H
        self.n_core = n_core

        if n_core > 0:
            self.register_buffer("gate_sh", d["gate_sh"].to(compute_dtype).clone())
            self.register_buffer("up_sh", d["up_sh"].to(compute_dtype).clone())
            self.register_buffer("down_sh", d["down_sh"].to(compute_dtype).clone())
        else:
            self.register_buffer("gate_sh", None)
            self.register_buffer("up_sh", None)
            self.register_buffer("down_sh", None)

        self.register_buffer("gate_exps_flat", d["gate_exps"].to(compute_dtype).reshape(E * d_exp, H).contiguous().clone())
        self.register_buffer("up_exps_flat", d["up_exps"].to(compute_dtype).reshape(E * d_exp, H).contiguous().clone())
        self.register_buffer("down_exps_flat", d["down_exps"].to(compute_dtype).permute(1, 0, 2).reshape(H, E * d_exp).contiguous().clone())

        self.router_w = nn.Parameter(d["router_w"].float().clone())
        eb = d.get("expert_bias", torch.zeros((E,), dtype=torch.float32)).float().clone()
        self.expert_bias = nn.Parameter(eb, requires_grad=(self.score_func == "sigmoid"))
        self.exp_scale = nn.Parameter(torch.ones((E,), dtype=torch.float32))

        if self.learn_neuron_scale:
            self.s_sh = nn.Parameter(torch.ones((n_core,), dtype=torch.float32)) if n_core > 0 else None
            self.s_exp = nn.Parameter(torch.ones((E, d_exp), dtype=torch.float32))
        else:
            self.register_parameter("s_sh", None)
            self.register_parameter("s_exp", None)

        # Shared expert LoRA
        if n_core > 0 and self.lora_r > 0:
            self.d_sh_A = nn.Parameter(torch.empty((lora_r, n_core), dtype=torch.float32))
            self.d_sh_B = nn.Parameter(torch.zeros((H, lora_r), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.d_sh_A, a=math.sqrt(5))
            self.g_sh_A = nn.Parameter(torch.empty((lora_r, H), dtype=torch.float32))
            self.g_sh_B = nn.Parameter(torch.zeros((n_core, lora_r), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.g_sh_A, a=math.sqrt(5))
            self.u_sh_A = nn.Parameter(torch.empty((lora_r, H), dtype=torch.float32))
            self.u_sh_B = nn.Parameter(torch.zeros((n_core, lora_r), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.u_sh_A, a=math.sqrt(5))
        else:
            for nm in ("d_sh_A", "d_sh_B", "g_sh_A", "g_sh_B", "u_sh_A", "u_sh_B"):
                self.register_parameter(nm, None)

        # Per-expert LoRA (zero-init B -> step 0 exact identity)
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
        wd = self.gate_exps_flat.dtype
        x2 = x.reshape(-1, self.H).to(wd)
        xf = x2.float()
        T = x2.shape[0]
        E, d_exp, H = self.E, self.d_exp, self.H

        if self.n_core > 0:
            g_sh = x2 @ self.gate_sh.T
            u_sh = x2 @ self.up_sh.T
            if self.g_sh_A is not None:
                g_sh = g_sh + ((xf @ self.g_sh_A.T) @ self.g_sh_B.T * self.scaling).to(wd)
                u_sh = u_sh + ((xf @ self.u_sh_A.T) @ self.u_sh_B.T * self.scaling).to(wd)
            a_sh = F.silu(g_sh) * u_sh
            a_sh_s = (a_sh.float() * self.s_sh[None, :]) if self.s_sh is not None else a_sh.float()
            y_sh = a_sh_s.to(wd) @ self.down_sh.T
            y_sh = y_sh.float()
            if self.d_sh_A is not None:
                y_sh = y_sh + ((a_sh_s @ self.d_sh_A.T) @ self.d_sh_B.T) * self.scaling
        else:
            y_sh = 0.0

        logits = xf @ self.router_w.T
        if self.score_func == "softmax":
            probs = F.softmax(logits, dim=-1)
        else:
            probs = torch.sigmoid(logits)
        with torch.no_grad():
            sel_s = (probs + self.expert_bias) if self.score_func == "sigmoid" else probs
            sel = sel_s.topk(self.k, dim=-1).indices
            mask = torch.zeros_like(probs)
            mask.scatter_(1, sel, 1.0)
            self.last_load = mask.mean(dim=0)
        self.last_probs = probs

        if self.route_norm:
            p_sel = probs * mask
            w_hard = p_sel / (p_sel.sum(dim=-1, keepdim=True) + 1e-20) * self.route_scale
            p_soft = probs / (probs.sum(dim=-1, keepdim=True) + 1e-20) * self.route_scale
        else:
            w_hard = probs * mask * self.route_scale
            p_soft = probs * self.route_scale
        w_st = w_hard + self.ste_alpha * (p_soft - p_soft.detach())

        g_all = (x2 @ self.gate_exps_flat.T).view(T, E, d_exp)
        u_all = (x2 @ self.up_exps_flat.T).view(T, E, d_exp)
        if self.g_exp_A is not None:
            xg = (xf @ self.g_exp_A.reshape(E * self.lora_r_exp, H).T).view(T, E, self.lora_r_exp).transpose(0, 1)
            g_all = g_all + (torch.bmm(xg, self.g_exp_B.transpose(1, 2)).transpose(0, 1) * self.scaling_exp).to(wd)
            xu = (xf @ self.u_exp_A.reshape(E * self.lora_r_exp, H).T).view(T, E, self.lora_r_exp).transpose(0, 1)
            u_all = u_all + (torch.bmm(xu, self.u_exp_B.transpose(1, 2)).transpose(0, 1) * self.scaling_exp).to(wd)

        a_all = F.silu(g_all) * u_all
        a_f = a_all.float()
        if self.s_exp is not None:
            a_f = a_f * self.s_exp[None, :, :]
        a_w = a_f * (w_st * self.exp_scale[None, :]).unsqueeze(-1)
        y_exp = (a_w.reshape(T, E * d_exp).to(wd) @ self.down_exps_flat.T).float()
        if self.d_exp_A is not None:
            ae = a_w.transpose(0, 1)
            tmp = torch.bmm(ae, self.d_exp_A.transpose(1, 2))
            y_exp = y_exp + torch.bmm(tmp, self.d_exp_B.transpose(1, 2)).sum(dim=0) * self.scaling_exp

        return (y_sh + y_exp).to(x.dtype).reshape(orig_shape)

    @torch.no_grad()
    def merge_to_dict(self, orig_d: dict[str, torch.Tensor], save_dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        E, d_exp, H = self.E, self.d_exp, self.H
        out: dict[str, torch.Tensor] = {}
        if self.n_core > 0:
            g_sh = self.gate_sh.float()
            u_sh = self.up_sh.float()
            d_sh = self.down_sh.float()
            if self.g_sh_A is not None:
                g_sh = g_sh + (self.g_sh_B @ self.g_sh_A) * self.scaling
                u_sh = u_sh + (self.u_sh_B @ self.u_sh_A) * self.scaling
                d_sh = d_sh + (self.d_sh_B @ self.d_sh_A) * self.scaling
            if self.s_sh is not None:
                d_sh = d_sh * self.s_sh[None, :]
            out["gate_sh"] = g_sh.to(save_dtype).cpu()
            out["up_sh"] = u_sh.to(save_dtype).cpu()
            out["down_sh"] = d_sh.to(save_dtype).cpu()
        else:
            out["gate_sh"] = torch.empty((0, H), dtype=save_dtype)
            out["up_sh"] = torch.empty((0, H), dtype=save_dtype)
            out["down_sh"] = torch.empty((H, 0), dtype=save_dtype)

        g_base = self.gate_exps_flat.view(E, d_exp, H)
        u_base = self.up_exps_flat.view(E, d_exp, H)
        d_base = self.down_exps_flat.view(H, E, d_exp).permute(1, 0, 2)

        g_m = torch.empty((E, d_exp, H), dtype=save_dtype, device="cpu")
        u_m = torch.empty((E, d_exp, H), dtype=save_dtype, device="cpu")
        d_m = torch.empty((E, H, d_exp), dtype=save_dtype, device="cpu")
        for e in range(E):
            ge = g_base[e].float()
            ue = u_base[e].float()
            de = d_base[e].float()
            if self.g_exp_A is not None:
                ge = ge + (self.g_exp_B[e] @ self.g_exp_A[e]) * self.scaling_exp
                ue = ue + (self.u_exp_B[e] @ self.u_exp_A[e]) * self.scaling_exp
                de = de + (self.d_exp_B[e] @ self.d_exp_A[e]) * self.scaling_exp
            if self.s_exp is not None:
                de = de * self.s_exp[e][None, :]
            de = de * self.exp_scale[e]
            g_m[e] = ge.to(save_dtype).cpu()
            u_m[e] = ue.to(save_dtype).cpu()
            d_m[e] = de.to(save_dtype).cpu()

        out["gate_exps"] = g_m
        out["up_exps"] = u_m
        out["down_exps"] = d_m
        out["router_w"] = self.router_w.detach().cpu().to(save_dtype)
        out["expert_bias"] = (self.expert_bias.detach().cpu().to(torch.float32)
                              if self.score_func == "sigmoid" else torch.zeros((E,), dtype=torch.float32))
        if "core_idx" in orig_d:
            out["core_idx"] = orig_d["core_idx"]
        if "exp_idx" in orig_d:
            out["exp_idx"] = orig_d["exp_idx"]
        return out


@torch.no_grad()
def precompute_teacher_top64(
    model,
    batches: list[torch.Tensor],
    topk: int = 32,
    store_hidden: bool = False,
    device: str = "cuda",
) -> list[dict[str, torch.Tensor]]:
    """Precompute dense teacher top-k token IDs, log-probabilities, tail mass, and optional final hidden states."""
    t0 = time.time()
    lm = _get_decoder(model)
    cache = []
    for row in batches:
        ids = row[None].to(device)
        if store_hidden:
            hs = lm(input_ids=ids, use_cache=False).last_hidden_state
            if _has_muse_softcap(model):
                tc = _get_text_config(model)
                raw = model.lm_head(hs) * float(tc.output_multiplier)
                cap = float(tc.final_logit_softcapping)
                lg = (cap * torch.tanh(raw / cap))[0, :-1].float()
            else:
                lg = model.lm_head(hs)[0, :-1].float()
            h_cpu = hs[0, :-1].to(torch.float16).cpu()
        else:
            lg = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
            h_cpu = None
        lp = F.log_softmax(lg, dim=-1)
        vals, idx = lp.topk(topk, dim=-1)
        tail_p = (1.0 - torch.exp(vals).sum(dim=-1)).clamp_min(1e-7)
        entry = dict(
            input_ids=row.cpu(),
            top_idx=idx.to(torch.int32).cpu(),
            top_lp=vals.to(torch.float16).cpu(),
            tail_p=tail_p.to(torch.float16).cpu(),
        )
        if h_cpu is not None:
            entry["final_hs"] = h_cpu
        cache.append(entry)
    print(f"[distill] Precomputed top-{topk}+tail teacher logprobs for {len(cache)} seqs in {time.time()-t0:.1f}s", flush=True)
    return cache


def distill_afmoe_kl(
    model,
    conv: dict[str, Any],
    teacher_cache: list[dict[str, torch.Tensor]],
    eval_fn=None,
    steps: int = 600,
    grad_accum: int = 4,
    lr_router: float = 3e-4,
    lr_lora: float = 1.5e-4,
    lr_norm: float = 5e-4,
    lr_scale: float = 5e-4,
    warmup_frac: float = 0.15,
    lora_r: int = 32,
    lora_r_exp: int = 4,
    ste_alpha: float = 0.15,
    learn_neuron_scale: bool = True,
    train_norms: bool = False,
    loss_mode: str = "kl",
    hs_loss_w: float = 0.0,
    lb_lr: float = 0.0,
    match_afmoe_no_softcap: bool = True,
    eval_every: int = 100,
    save_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    verbose: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """End-to-end top-k + tail-bucket KL/JSD distillation of native MoE routers + mergeable LoRA + scales.

    When `match_afmoe_no_softcap=True` and model is Muse-Glimmer, student logits are computed WITHOUT
    `final_logit_softcapping=20` using a trainable `output_norm` (matching unmodified `afmoe.cpp`!).
    """
    t0 = time.time()
    lm = _get_decoder(model)
    tc = _get_text_config(model)
    cfg = conv["config"]
    k = int(cfg["k"])
    rs = float(cfg["route_scale"])
    sf = str(cfg.get("score_func", "sigmoid"))
    rn = bool(cfg.get("route_norm", False))
    has_softcap = _has_muse_softcap(model)
    use_no_softcap = bool(match_afmoe_no_softcap and has_softcap)
    cap = float(getattr(tc, "final_logit_softcapping", 20.0)) if has_softcap else 0.0
    out_mult = float(getattr(tc, "output_multiplier", 1.0)) if has_softcap else 1.0
    rms_eps = float(getattr(tc, "rms_norm_eps", 1e-5))
    compute_dtype = _infer_dtype(model, device)

    for p in model.parameters():
        p.requires_grad_(False)

    saved_mlps = {}
    trainable_router, trainable_lora, trainable_scale, trainable_norm = [], [], [], []
    mod_map: dict[int, AfmoeTrainableMLP] = {}
    for i, d in conv["moe_layers"].items():
        saved_mlps[i] = lm.layers[i].mlp.to("cpu")
        tm = AfmoeTrainableMLP(
            d, k=k, route_scale=rs, score_func=sf, route_norm=rn,
            lora_r=lora_r, lora_alpha=float(lora_r),
            lora_r_exp=lora_r_exp, lora_alpha_exp=float(lora_r_exp),
            ste_alpha=ste_alpha, learn_neuron_scale=learn_neuron_scale,
            compute_dtype=compute_dtype,
        ).to(device)
        lm.layers[i].mlp = tm
        mod_map[i] = tm
        trainable_router.append(tm.router_w)
        if tm.expert_bias.requires_grad:
            trainable_router.append(tm.expert_bias)
        trainable_scale.append(tm.exp_scale)
        if tm.s_sh is not None:
            trainable_scale.append(tm.s_sh)
        if tm.s_exp is not None:
            trainable_scale.append(tm.s_exp)
        if tm.d_sh_A is not None:
            trainable_lora.extend([tm.d_sh_A, tm.d_sh_B, tm.g_sh_A, tm.g_sh_B, tm.u_sh_A, tm.u_sh_B])
        if tm.d_exp_A is not None:
            trainable_lora.extend([tm.g_exp_A, tm.g_exp_B, tm.u_exp_A, tm.u_exp_B, tm.d_exp_A, tm.d_exp_B])

        if train_norms:
            for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                mod_n = getattr(lm.layers[i], nm, None)
                if mod_n is not None and hasattr(mod_n, "weight"):
                    mod_n.weight.requires_grad_(True)
                    trainable_norm.append(mod_n.weight)
    _empty_cache(device)

    trained_out_norm = None
    if use_no_softcap:
        init_w = conv.get("output_norm")
        if init_w is None:
            init_w = lm.norm.weight.detach().float() * out_mult * 0.55
        trained_out_norm = nn.Parameter(init_w.to(device=device, dtype=torch.float32).clone())
        trainable_norm.append(trained_out_norm)
    elif train_norms and hasattr(lm, "norm") and hasattr(lm.norm, "weight"):
        lm.norm.weight.requires_grad_(True)
        trainable_norm.append(lm.norm.weight)

    was_training = lm.training
    lm.train()
    use_gc = str(device).startswith("cuda")
    if use_gc:
        lm.gradient_checkpointing = True
    emb_hook = lm.embed_tokens.register_forward_hook(
        lambda m, a, o: o.requires_grad_(True) if (use_gc and lm.gradient_checkpointing) else o
    )

    param_groups = [{"params": trainable_router, "lr": lr_router, "weight_decay": 1e-4}]
    if trainable_lora:
        param_groups.append({"params": trainable_lora, "lr": lr_lora, "weight_decay": 1e-4})
    if trainable_scale:
        param_groups.append({"params": trainable_scale, "lr": lr_scale, "weight_decay": 0.0})
    if trainable_norm:
        param_groups.append({"params": trainable_norm, "lr": lr_norm, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups)

    warmup_steps = int(steps * warmup_frac)

    def _lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return max(0.05, float(step_idx + 1) / warmup_steps)
        prog = float(step_idx - warmup_steps) / max(1, steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    all_params = trainable_router + trainable_lora + trainable_scale + trainable_norm
    n_seq = len(teacher_cache)
    gen = torch.Generator().manual_seed(42)
    hist = []
    running_loss = 0.0
    if verbose:
        print(
            f"[distill] {steps} steps x accum={grad_accum} (lora_r={lora_r}, r_exp={lora_r_exp}, "
            f"loss={loss_mode}, hs_w={hs_loss_w}, n_scale={learn_neuron_scale}, norms={train_norms}, "
            f"warmup={warmup_steps}, lb_lr={lb_lr}, no_softcap={use_no_softcap}, n_seq={n_seq})",
            flush=True,
        )

    saved_norm_w = None
    if use_no_softcap:
        saved_norm_w = lm.norm.weight.data.clone()
        lm.norm.weight.data.fill_(1.0)

    def _student_fwd(ids):
        h = lm(input_ids=ids, use_cache=False).last_hidden_state
        if use_no_softcap and trained_out_norm is not None:
            hf = h.float()
            hn = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + rms_eps) * trained_out_norm
            lg = model.lm_head(hn.to(h.dtype))[0, :-1].float()
        elif has_softcap:
            raw_lg = model.lm_head(h) * out_mult
            lg = (cap * torch.tanh(raw_lg / cap))[0, :-1].float()
        else:
            lg = model.lm_head(h)[0, :-1].float()
        return lg, h[0, :-1].float()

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

                lg, h_st = _student_fwd(ids)
                s_logp_full = F.log_softmax(lg, dim=-1)
                s_top_lp = s_logp_full.gather(-1, t_idx)
                s_top_p = torch.exp(s_top_lp)
                tail_q = (1.0 - s_top_p.sum(dim=-1)).clamp_min(1e-7)
                tail_lq = torch.log(tail_q)
                tail_lp = torch.log(tail_p)

                if loss_mode == "kl":
                    kl_tok = (t_p * (t_lp - s_top_lp)).sum(dim=-1) + tail_p * (tail_lp - tail_lq)
                elif loss_mode == "jsd":
                    m_p = 0.5 * (t_p + s_top_p)
                    m_lp = torch.log(m_p.clamp_min(1e-12))
                    m_tail = 0.5 * (tail_p + tail_q)
                    m_lt = torch.log(m_tail.clamp_min(1e-12))
                    kl_tm = (t_p * (t_lp - m_lp)).sum(dim=-1) + tail_p * (tail_lp - m_lt)
                    kl_sm = (s_top_p * (s_top_lp - m_lp)).sum(dim=-1) + tail_q * (tail_lq - m_lt)
                    kl_tok = 0.5 * (kl_tm + kl_sm)
                elif loss_mode == "kl_skew":
                    # Forward-heavy skew (0.8 fwd + 0.2 rev) suppresses mode-dropping
                    m_p = 0.2 * t_p + 0.8 * s_top_p
                    m_lp = torch.log(m_p.clamp_min(1e-12))
                    m_tail = 0.2 * tail_p + 0.8 * tail_q
                    m_lt = torch.log(m_tail.clamp_min(1e-12))
                    kl_tok = ((t_p * (t_lp - s_top_lp)).sum(dim=-1) + tail_p * (tail_lp - tail_lq)) * 0.7 + \
                             ((s_top_p * (s_top_lp - m_lp)).sum(dim=-1) + tail_q * (tail_lq - m_lt)) * 0.3
                else:
                    raise ValueError(f"Unknown loss_mode={loss_mode!r}")

                loss = kl_tok.mean()
                if hs_loss_w > 0 and "final_hs" in item:
                    ht = item["final_hs"].to(device, dtype=torch.float32)
                    cos_l = (1.0 - F.cosine_similarity(h_st, ht, dim=-1)).mean()
                    loss = loss + hs_loss_w * cos_l

                (loss / grad_accum).backward()
                step_loss += float(loss.item()) / grad_accum

            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            sched.step()
            running_loss += step_loss

            if lb_lr > 0 and sf == "sigmoid":
                with torch.no_grad():
                    for tm in mod_map.values():
                        if tm.last_load is not None:
                            tgt_l = k / float(tm.E)
                            err = (tgt_l - tm.last_load).clamp(-tgt_l, tgt_l)
                            tm.expert_bias.add_(err * lb_lr)
                            tm.expert_bias.sub_(tm.expert_bias.mean())

            if step % eval_every == 0 or step == steps:
                denom = eval_every if step % eval_every == 0 else (step % eval_every)
                avg_l = running_loss / denom
                running_loss = 0.0
                ev = {}
                if eval_fn is not None:
                    with torch.no_grad():
                        if use_gc:
                            lm.gradient_checkpointing = False
                        ev = eval_fn(trained_out_norm.detach() if trained_out_norm is not None else None)
                        if use_gc:
                            lm.gradient_checkpointing = True
                entry = dict(step=step, loss=round(avg_l, 5), sec=round(time.time() - t0, 1), **ev)
                hist.append(entry)
                if verbose:
                    print(f"  step {step:3d}/{steps}: loss={avg_l:.4f} | eval={ev} ({time.time()-t0:.1f}s)", flush=True)
    except BaseException:
        for i in list(mod_map.keys()):
            lm.layers[i].mlp = None
        mod_map.clear()
        del opt, sched
        _empty_cache(device)
        for i, mlp_cpu in saved_mlps.items():
            lm.layers[i].mlp = mlp_cpu.to(device)
        del saved_mlps
        _empty_cache(device)
        raise
    finally:
        emb_hook.remove()
        if use_gc:
            lm.gradient_checkpointing = False
        lm.train(was_training)
        if saved_norm_w is not None:
            lm.norm.weight.data.copy_(saved_norm_w)

    new_layers = {}
    out_norm_cpu = trained_out_norm.detach().cpu().to(save_dtype) if trained_out_norm is not None else None
    for p in trainable_norm:
        p.requires_grad_(False)
    for i in list(mod_map.keys()):
        tm = mod_map.pop(i)
        new_layers[i] = tm.merge_to_dict(conv["moe_layers"][i], save_dtype=save_dtype)
        lm.layers[i].mlp = None
        del tm
    del mod_map, opt, sched
    _empty_cache(device)
    for i, mlp_cpu in saved_mlps.items():
        lm.layers[i].mlp = mlp_cpu.to(device)
    del saved_mlps
    _empty_cache(device)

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
            loss_mode=loss_mode,
            hs_loss_w=hs_loss_w,
            learn_neuron_scale=learn_neuron_scale,
            train_norms=train_norms,
            warmup_frac=warmup_frac,
            match_afmoe_no_softcap=use_no_softcap,
        ),
        distill_history=hist,
    )
    if verbose:
        print(f"[distill] DONE & merged in {time.time()-t0:.1f}s", flush=True)
    return new_conv, hist
