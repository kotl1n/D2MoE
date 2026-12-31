"""Fast CPU unit tests for D2MoE Native v2 (`FullWeightAfmoeK1MLP`, `FusedAdafactorSR`, `convert_layer_prox_ridge`)."""
import torch
import torch.nn.functional as F

from d2moe.fullweight_afmoe import (
    FullWeightAfmoeK1MLP,
    FusedAdafactorSR,
    bf16_stochastic_round_add_,
    convert_layer_prox_ridge,
)


def test_bf16_stochastic_rounding_unbiased():
    for val in (0.006123456, -0.006123456):
        w = torch.full((200_000,), val, dtype=torch.bfloat16)
        delta = torch.full((200_000,), 1.23e-5, dtype=torch.float32)
        target = w[0].float().item() + 1.23e-5
        bf16_stochastic_round_add_(w, delta)
        assert abs(w.float().mean().item() - target) < 5e-6


def test_prox_ridge_and_fullweight_k1_forward_backward():
    torch.manual_seed(0)
    H, N, T = 64, 192, 512
    S, E, d_exp = 32, 4, 32
    G = torch.randn(N, H, dtype=torch.bfloat16) * 0.05
    U = torch.randn(N, H, dtype=torch.bfloat16) * 0.05
    D = torch.randn(H, N, dtype=torch.bfloat16) * 0.05
    X = torch.randn(T, H, dtype=torch.bfloat16)

    g_sh, u_sh, d_sh, g_exp, u_exp, d_exp_fit, W_r, eb, mse0, mse1 = convert_layer_prox_ridge(
        X, G, U, D, S=S, E=E, d_exp=d_exp, lam_mult=1.0
    )
    assert mse1 < mse0
    assert g_exp.shape == (E, d_exp, H)
    assert d_exp_fit.shape == (E, H, d_exp)

    mod = FullWeightAfmoeK1MLP(g_sh, u_sh, d_sh, g_exp, u_exp, d_exp_fit, W_r, eb, ste_alpha=0.1)
    # Verify exact k=1 forward parity between train (STE) and eval (sparse)!
    x_test = torch.randn(2, 16, H, dtype=torch.bfloat16)
    mod.train()
    y_tr = mod(x_test)
    mod.eval()
    y_ev = mod(x_test)
    assert torch.allclose(y_tr.float(), y_ev.float(), atol=1e-3)

    # Verify FusedAdafactorSR steps cleanly and frees .grad immediately!
    params = [(p, 1.0) for p in mod.parameters()]
    opt = FusedAdafactorSR(params)
    opt.step_count = 1
    opt.cur_lr = 1e-3
    mod.train()
    y = mod(x_test)
    loss = y.float().pow(2).mean()
    loss.backward()
    for p in mod.parameters():
        assert p.grad is None
    opt.remove()
    exp_d = mod.to_export_dict()
    assert exp_d["gate_exps"].shape == (E, d_exp, H)
