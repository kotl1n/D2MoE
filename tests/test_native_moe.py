"""Fast self-contained unit & integration tests for native zero-fork D2MoE."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from d2moe.export_standard_moe import export_dense_to_qwen3moe_hf, export_muse_to_afmoe_hf
from d2moe.standard_moe import (
    AfmoePatch,
    AfmoeTrainableMLP,
    _precompute_token_grams,
    afmoe_forward_layer,
    compute_oracle_scores,
    compute_routing_weights,
    convert_model_to_afmoe,
    distill_afmoe_kl,
    optimize_router_ste,
    partition_layer,
    precompute_teacher_top64,
    ridge_refit_down,
)
from experiments.verify_muse_afmoe import MiniMuseGlimmer


def test_compute_routing_weights():
    torch.manual_seed(0)
    T, E, k = 16, 12, 4
    logits = torch.randn(T, E)
    bias = torch.randn(E) * 0.1

    # Sigmoid + route_norm=True -> exact top-k active and sum == route_scale
    scores_sn, idx_sn, w_sn = compute_routing_weights(logits, bias, k=k, route_scale=float(k), score_func="sigmoid", route_norm=True)
    assert scores_sn.shape == (T, E)
    assert idx_sn.shape == (T, k)
    assert w_sn.shape == (T, k)
    assert torch.allclose(w_sn.sum(dim=-1), torch.full((T,), float(k)), atol=1e-5)

    # Sigmoid + route_norm=False -> equals raw sigmoid * route_scale
    _, idx_su, w_su = compute_routing_weights(logits, bias, k=k, route_scale=2.0, score_func="sigmoid", route_norm=False)
    expected_top = torch.sigmoid(logits).gather(1, idx_su) * 2.0
    assert torch.allclose(w_su, expected_top, atol=1e-5)

    # Softmax + route_norm=True -> exact top-k active and sum == route_scale
    _, idx_sm, w_sm = compute_routing_weights(logits, None, k=k, route_scale=3.0, score_func="softmax", route_norm=True)
    assert idx_sm.shape == (T, k)
    assert w_sm.shape == (T, k)
    assert torch.allclose(w_sm.sum(dim=-1), torch.full((T,), 3.0), atol=1e-5)


def test_gram_matrix_ste_parity_and_bias_grad():
    torch.manual_seed(1)
    T, H, E, k = 32, 16, 8, 3
    Y_exps = torch.randn(T, E, H)
    R = torch.randn(T, H)
    G, c, r = _precompute_token_grams(R, Y_exps, chunk=16, device=torch.device("cpu"))
    w = torch.rand(T, E)
    w = w / w.sum(dim=-1, keepdim=True) * k

    # Explicit einsum MSE per token vs exact E x E Gram quadratic form
    mse_exp = (torch.einsum("te,teh->th", w, Y_exps) - R).pow(2).sum(dim=-1)
    mse_gram = torch.einsum("te,tef,tf->t", w, G, w) - 2.0 * (w * c).sum(dim=-1) + r
    rel_diff = (mse_exp - mse_gram).abs().max() / mse_exp.abs().max().clamp_min(1e-6)
    assert rel_diff.item() < 1e-5, f"Gram parity failed: rel_diff={rel_diff.item():.3e}"

    # Check expert_bias gets nonzero gradient when sel_loss_w > 0 via optimize_router_ste
    X = torch.randn(T, H)
    W0 = torch.randn(E, H) * 0.1
    b0 = torch.zeros(E)
    W_opt, b_opt = optimize_router_ste(
        X, R, None, Y_exps, W0, b0, k=k, route_scale=float(k),
        score_func="sigmoid", route_norm=True, steps=10, batch_size=32,
        lr=1e-2, aux_rank_w=0.05, sel_loss_w=0.2, ste_alpha=0.15, seed=0,
    )
    assert torch.isfinite(W_opt).all() and torch.isfinite(b_opt).all()
    assert (b_opt - b0).abs().max().item() > 1e-4, "expert_bias did not update under sel_loss_w=0.2"


def test_compute_oracle_scores_modes():
    torch.manual_seed(2)
    T, H, E, k = 16, 12, 8, 3
    Y_exps = torch.randn(T, E, H)
    R = torch.randn(T, H)
    G, c, _ = _precompute_token_grams(R, Y_exps, chunk=8, device=torch.device("cpu"))

    s_norm = compute_oracle_scores(R, Y_exps, oracle_mode="norm", k=k)
    s_marg = compute_oracle_scores(R, Y_exps, oracle_mode="marginal", k=k)
    s_omp = compute_oracle_scores(R, Y_exps, oracle_mode="omp", k=k, G_pre=G, c_pre=c)

    for s in (s_norm, s_marg, s_omp):
        assert s.shape == (T, E)
        assert torch.isfinite(s).all()
    assert torch.allclose(s_norm, Y_exps.norm(dim=-1), atol=1e-5)
    # OMP selects exactly k experts with scores > 0 strictly above unselected (< 0)
    assert (s_omp > 0).sum(dim=-1).eq(k).all()


def test_partition_em_and_block_all_refit():
    torch.manual_seed(3)
    T, H, N = 768, 32, 96
    d_exp, S, E, k = 16, 2, 4, 2
    g_w = torch.randn(N, H) * 0.2
    u_w = torch.randn(N, H) * 0.2
    d_w = torch.randn(H, N) * 0.2
    X = torch.randn(T, H)
    A = F.silu(X @ g_w.t()) * (X @ u_w.t())
    Y = A @ d_w.t()

    core, exps = partition_layer(
        g_w, u_w, d_w, X, d_exp=d_exp, n_shared=S, n_experts=E,
        core_mode="dense_core", cluster_mode="abs", seed=0,
    )
    assert core.numel() == S * d_exp
    assert exps.shape == (E, d_exp)
    all_idx = torch.cat([core, exps.reshape(-1)]).sort().values
    assert torch.equal(all_idx, torch.arange(N))

    # Build simple layer dict and verify block_all ridge_refit_down lowers val MSE
    g_sh, u_sh, d_sh = g_w[core], u_w[core], d_w[:, core]
    g_e = g_w[exps]
    u_e = u_w[exps]
    d_e = d_w[:, exps].permute(1, 0, 2).contiguous()
    W_r = torch.randn(E, H) * 0.1
    b_s = torch.zeros(E)
    d_sh_n, d_e_n, mse_b, mse_a, lam = ridge_refit_down(
        X, Y, g_sh, u_sh, d_sh, g_e, u_e, d_e, W_r, b_s,
        k=k, route_scale=float(k), score_func="sigmoid", route_norm=True,
        refit_mode="block_all", block_iters=2,
    )
    assert d_sh_n is not None and d_sh_n.shape == d_sh.shape
    assert d_e_n.shape == d_e.shape
    assert mse_a <= mse_b + 1e-6, f"block_all did not improve/preserve val MSE: {mse_b:.5f} -> {mse_a:.5f}"


@pytest.mark.parametrize("n_shared", [2, 0])
def test_trainable_mlp_merge_equivalence(n_shared: int):
    torch.manual_seed(4)
    H, d_exp, E, k = 32, 8, 6, 3
    d = {
        "router_w": torch.randn(E, H) * 0.2,
        "expert_bias": torch.randn(E) * 0.05,
        "gate_exps": torch.randn(E, d_exp, H) * 0.2,
        "up_exps": torch.randn(E, d_exp, H) * 0.2,
        "down_exps": torch.randn(E, H, d_exp) * 0.2,
    }
    if n_shared > 0:
        n_core = n_shared * d_exp
        d["gate_sh"] = torch.randn(n_core, H) * 0.2
        d["up_sh"] = torch.randn(n_core, H) * 0.2
        d["down_sh"] = torch.randn(H, n_core) * 0.2

    mlp = AfmoeTrainableMLP(
        d, k=k, route_scale=float(k), score_func="sigmoid", route_norm=True,
        lora_r=4, lora_r_exp=2, learn_neuron_scale=True, compute_dtype=torch.float32,
    )
    # Perturb LoRA B matrices, neuron scales, and expert scales
    with torch.no_grad():
        if mlp.g_sh_B is not None:
            mlp.g_sh_B.normal_(0, 0.05)
            mlp.u_sh_B.normal_(0, 0.05)
            mlp.d_sh_B.normal_(0, 0.05)
        mlp.g_exp_B.normal_(0, 0.05)
        mlp.u_exp_B.normal_(0, 0.05)
        mlp.d_exp_B.normal_(0, 0.05)
        if mlp.s_sh is not None:
            mlp.s_sh.uniform_(0.8, 1.2)
        mlp.s_exp.uniform_(0.8, 1.2)
        mlp.exp_scale.uniform_(0.8, 1.2)

    merged = mlp.merge_to_dict(d, save_dtype=torch.float32)
    x = torch.randn(1, 10, H)
    with torch.no_grad():
        y_train = mlp(x)
        y_merged = afmoe_forward_layer(
            x.view(-1, H),
            merged["gate_sh"], merged["up_sh"], merged["down_sh"],
            merged["gate_exps"], merged["up_exps"], merged["down_exps"],
            merged["router_w"], merged["expert_bias"],
            k=k, route_scale=float(k), score_func="sigmoid", route_norm=True,
        ).view_as(y_train)
    max_diff = (y_train - y_merged).abs().max().item()
    assert max_diff < 1e-4, f"merge_to_dict mismatch (n_shared={n_shared}): max_diff={max_diff:.3e}"


def test_mini_muse_afmoe_hf_roundtrip(tmp_path: Path):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    model = MiniMuseGlimmer(vocab_size=256, H=128, N=384, L=4, n_q=4, n_kv=2).eval()
    calib = [torch.randint(10, 200, (64,)) for _ in range(8)]
    test_ids = torch.randint(10, 200, (1, 16))

    conv = convert_model_to_afmoe(
        model, calib, num_dense_layers=1, d_exp=32, n_shared=3, n_experts=9, k=3,
        route_norm=True, route_scale=3.0, score_func="sigmoid",
        router_steps=10, max_calib_tokens=512, save_dtype=torch.float32, device="cpu", verbose=False,
    )
    tc = precompute_teacher_top64(model, calib[:2], topk=16, device="cpu")
    conv_d, _ = distill_afmoe_kl(
        model, conv, tc, steps=2, grad_accum=1, lora_r=4, lora_r_exp=2,
        match_afmoe_no_softcap=True, eval_every=2, save_dtype=torch.float32, device="cpu", verbose=False,
    )

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    hf_dir = tmp_path / "afmoe_hf"
    export_muse_to_afmoe_hf(model, src_dir, hf_dir, converted=conv_d, route_norm_override=True)

    nat, info = AutoModelForCausalLM.from_pretrained(str(hf_dir), trust_remote_code=False, dtype=torch.float32, output_loading_info=True)
    nat.eval()
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"], info

    lm = model.model.language_model
    saved_nw = lm.norm.weight.data.clone()
    lm.norm.weight.data.copy_(conv_d["output_norm"].float())
    try:
        with torch.no_grad(), AfmoePatch(lm, conv_d, device="cpu", dtype=torch.float32):
            lg_nat = nat(input_ids=test_ids, use_cache=False).logits[0].float()
            lg_patch = model.lm_head(lm(input_ids=test_ids, use_cache=False).last_hidden_state)[0].float()
    finally:
        lm.norm.weight.data.copy_(saved_nw)

    top1_eq = (lg_nat.argmax(-1) == lg_patch.argmax(-1)).float().mean().item()
    assert top1_eq >= 0.85, f"MiniMuse Afmoe parity too low: top1_eq={top1_eq:.4f}"


def test_tiny_qwen3_to_qwen3moe_hf_roundtrip(tmp_path: Path):
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=192,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=256, tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    calib = [torch.randint(0, 256, (64,)) for _ in range(8)]
    conv = convert_model_to_afmoe(
        model, calib, num_dense_layers=0, d_exp=32, n_shared=0, n_experts=6, k=3,
        score_func="softmax", route_norm=True, route_scale=3.0,
        router_steps=10, max_calib_tokens=512, save_dtype=torch.float32, device="cpu", verbose=False,
    )

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    hf_dir = tmp_path / "qwen3moe_hf"
    export_dense_to_qwen3moe_hf(
        model, src_dir, hf_dir, conv["moe_layers"], d_exp=32, n_experts=6, k=3, expert_down_scale=3.0,
    )

    nat, info = AutoModelForCausalLM.from_pretrained(str(hf_dir), trust_remote_code=False, dtype=torch.float32, output_loading_info=True)
    nat.eval()
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"], info

    # Layer-0 MLP fp32 parity accounting for bf16 checkpoint serialization
    x = torch.randn(1, 8, 64)
    md = conv["moe_layers"][0]
    with torch.no_grad():
        y_nat = nat.model.layers[0].mlp(x)[0]
        if isinstance(y_nat, tuple):
            y_nat = y_nat[0]
        y_ref = afmoe_forward_layer(
            x.view(-1, 64),
            torch.empty((0, 64)), torch.empty((0, 64)), torch.empty((64, 0)),
            md["gate_exps"], md["up_exps"], md["down_exps"],
            md["router_w"], None, k=3, route_scale=3.0, score_func="softmax", route_norm=True,
        ).view_as(y_nat)
    max_diff = (y_nat - y_ref).abs().max().item()
    assert max_diff < 1e-2, f"Qwen3Moe Layer-0 MLP mismatch: max_diff={max_diff:.3e}"
