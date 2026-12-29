"""Fast real FP8 E4M3FN Triton speed benchmark for Muse-Glimmer-1.5-30B on RTX PRO 6000 Blackwell:
  - Single-layer T=1 dense FP8 FFN vs sparse upfirst-50 FP8 FFN (exact FP8 up, rank-64 router,
    indexed FP8 gate 75% candidates, indexed FP8 down 50% active, packed 2-bit fill 50% skipped).
  - Merges results under key "fp8" into $D2MOE_ROOT/speed_bench.json.
"""
import json
import os
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = os.environ.get("D2MOE_ROOT", "/marimo/moe")
OUT = os.path.join(ROOT, "speed_bench.json")
H, N, L = 6656, 19968, 52
RANK = 64


@triton.jit
def _dense_fp8_matvec_kernel(Wq_ptr, scale_ptr, x_ptr, out_ptr, K, n_rows, stride_wn, BLOCK_K: tl.constexpr):
    row_i = tl.program_id(0)
    if row_i >= n_rows:
        return
    w_row = Wq_ptr + row_i.to(tl.int64) * stride_wn
    sc = tl.load(scale_ptr + row_i)
    acc = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs
        mask = k < K
        w = tl.load(w_row + k, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + k, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(w * x, axis=0)
    tl.store(out_ptr + row_i, acc * sc)


@triton.jit
def _indexed_dot_fp8_kernel(Wq_ptr, scale_ptr, idx_ptr, x_ptr, out_ptr, K, n_rows, stride_wn, BLOCK_K: tl.constexpr):
    row_i = tl.program_id(0)
    if row_i >= n_rows:
        return
    r = tl.load(idx_ptr + row_i)
    w_row = Wq_ptr + r.to(tl.int64) * stride_wn
    sc = tl.load(scale_ptr + r)
    acc = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs
        mask = k < K
        w = tl.load(w_row + k, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + k, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(w * x, axis=0)
    tl.store(out_ptr + row_i, acc * sc)


@triton.jit
def _sparse_down_fp8_split_k_kernel(
    Dq_ptr, scale_ptr, idx_ptr, a_ptr, part_ptr,
    H_dim, n_rows, stride_dn, stride_ph,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H_dim
    start = pid_k * ROWS_PER_PROG
    end = tl.minimum(start + ROWS_PER_PROG, n_rows)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for i in range(start, end):
        r = tl.load(idx_ptr + i)
        a = tl.load(a_ptr + i).to(tl.float32) * tl.load(scale_ptr + r)
        d = tl.load(Dq_ptr + r.to(tl.int64) * stride_dn + offs, mask=mask, other=0.0).to(tl.float32)
        acc += a * d
    tl.store(part_ptr + pid_k * stride_ph + offs, acc, mask=mask)


@triton.jit
def _int2_fill_split_k_kernel(
    D2_ptr, scale_ptr, idx_ptr, a_ptr, part_ptr,
    H_dim_packed, n_rows, stride_dn, stride_ph,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = offs < H_dim_packed
    start = pid_k * ROWS_PER_PROG
    end = tl.minimum(start + ROWS_PER_PROG, n_rows)
    acc0 = tl.zeros((BLOCK_P,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_P,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_P,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_P,), dtype=tl.float32)
    for i in range(start, end):
        r = tl.load(idx_ptr + i)
        a = tl.load(a_ptr + i).to(tl.float32) * tl.load(scale_ptr + r)
        b = tl.load(D2_ptr + r.to(tl.int64) * stride_dn + offs, mask=mask, other=0).to(tl.int32)
        acc0 += a * ((b & 3) * 2 - 3).to(tl.float32)
        acc1 += a * (((b >> 2) & 3) * 2 - 3).to(tl.float32)
        acc2 += a * (((b >> 4) & 3) * 2 - 3).to(tl.float32)
        acc3 += a * (((b >> 6) & 3) * 2 - 3).to(tl.float32)
    base = part_ptr + pid_k * stride_ph + offs * 4
    tl.store(base + 0, acc0, mask=mask)
    tl.store(base + 1, acc1, mask=mask)
    tl.store(base + 2, acc2, mask=mask)
    tl.store(base + 3, acc3, mask=mask)


def cuda_time_ms(fn, warmup=25, rep=150):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(rep):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / rep


def main():
    data = json.load(open(OUT)) if os.path.exists(OUT) else {}
    e2e = data.get("e2e", {})
    eff_bw = data.get("gpu_ffn", {}).get("eff_bw_tbs", 1.43)
    non_ffn_bf16 = e2e.get("muse_non_ffn_ms", 16.90)
    # Approximate FP8 attention weights (~0.55x non_ffn time; ~16.9ms includes norms/KV/lm_head)
    non_ffn_fp8_est = non_ffn_bf16 * 0.65

    dev = "cuda"
    torch.manual_seed(0)
    W_up = (torch.randn(N, H, device=dev, dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
    W_gate = (torch.randn(N, H, device=dev, dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
    W_down = (torch.randn(N, H, device=dev, dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
    D2 = torch.randint(0, 255, (N, H // 4), device=dev, dtype=torch.uint8)
    scale = torch.full((N,), 0.001, device=dev, dtype=torch.float32)
    P = torch.randn(RANK, H, device=dev, dtype=torch.bfloat16) * 0.02
    Q = torch.randn(N, RANK, device=dev, dtype=torch.bfloat16) * 0.02
    x = torch.randn(H, device=dev, dtype=torch.bfloat16)
    x_row = x[None]
    all_idx = torch.arange(N, device=dev, dtype=torch.int32)
    out_up = torch.empty(N, device=dev, dtype=torch.float32)
    out_g = torch.empty(N, device=dev, dtype=torch.float32)
    BLOCK_K, BLOCK_H, BLOCK_P = 1024, 128, 128
    RPS, RPS2 = 256, 512

    n_sk_full = (N + RPS - 1) // RPS
    part_full = torch.empty((n_sk_full, H), device=dev, dtype=torch.float32)

    def dense_fp8():
        _dense_fp8_matvec_kernel[(N,)](W_up, scale, x, out_up, H, N, W_up.stride(0), BLOCK_K=BLOCK_K)
        _dense_fp8_matvec_kernel[(N,)](W_gate, scale, x, out_g, H, N, W_gate.stride(0), BLOCK_K=BLOCK_K)
        a = F.silu(out_g) * out_up
        _sparse_down_fp8_split_k_kernel[((H + BLOCK_H - 1) // BLOCK_H, n_sk_full)](
            W_down, scale, all_idx, a, part_full, H, N, W_down.stride(0), part_full.stride(0),
            ROWS_PER_PROG=RPS, BLOCK_H=BLOCK_H
        )
        return part_full.sum(0)

    t_dense = cuda_time_ms(dense_fp8)
    active, cascade = 0.50, 0.25
    n_act, n_cand = round(active * N), min(N, round((active + cascade) * N))
    n_skip = N - n_act
    perm = torch.randperm(N, device=dev, dtype=torch.int32)
    idx_cand = perm[:n_cand].sort().values.contiguous()
    idx_act = perm[:n_act].sort().values.contiguous()
    idx_skip = perm[n_act:].sort().values.contiguous()
    a_act = torch.randn(n_act, device=dev, dtype=torch.float32)
    a_skip = torch.randn(n_skip, device=dev, dtype=torch.float32)
    n_sk_act = (n_act + RPS - 1) // RPS
    n_sk_skip = (n_skip + RPS2 - 1) // RPS2
    part_act = torch.empty((n_sk_act, H), device=dev, dtype=torch.float32)
    part_skip = torch.empty((n_sk_skip, H), device=dev, dtype=torch.float32)
    cand_out = torch.empty(n_cand, device=dev, dtype=torch.float32)

    t_router = cuda_time_ms(lambda: F.linear(F.linear(x_row, P), Q))
    t_up = cuda_time_ms(lambda: _dense_fp8_matvec_kernel[(N,)](W_up, scale, x, out_up, H, N, W_up.stride(0), BLOCK_K=BLOCK_K))
    t_gate = cuda_time_ms(lambda: _indexed_dot_fp8_kernel[(n_cand,)](W_gate, scale, idx_cand, x, cand_out, H, n_cand, W_gate.stride(0), BLOCK_K=BLOCK_K))
    t_down = cuda_time_ms(lambda: _sparse_down_fp8_split_k_kernel[((H + BLOCK_H - 1) // BLOCK_H, n_sk_act)](
        W_down, scale, idx_act, a_act, part_act, H, n_act, W_down.stride(0), part_act.stride(0),
        ROWS_PER_PROG=RPS, BLOCK_H=BLOCK_H
    ))
    t_fill2 = cuda_time_ms(lambda: _int2_fill_split_k_kernel[((H // 4 + BLOCK_P - 1) // BLOCK_P, n_sk_skip)](
        D2, scale, idx_skip, a_skip, part_skip, H // 4, n_skip, D2.stride(0), part_skip.stride(0),
        ROWS_PER_PROG=RPS2, BLOCK_P=BLOCK_P
    ))
    t_sparse = t_router + t_up + t_gate + t_down + t_fill2

    # Bandwidth-ceiling projections at measured effective BW (1.43 TB/s from Dense BF16)
    bytes_dense_fp8 = 3 * N * H * 1
    bytes_up50_fp8 = (N + n_cand + n_act) * H * 1 + n_skip * H * 0.25 + (RANK * H + N * RANK) * 2
    theo_dense_fp8_ms = bytes_dense_fp8 / (eff_bw * 1e12) * 1e3
    theo_up50_fp8_ms = bytes_up50_fp8 / (eff_bw * 1e12) * 1e3

    fp8 = dict(
        dense_fp8_ffn_ms=t_dense,
        upfirst_50_fp8_ffn_ms=t_sparse,
        router_ms=t_router, up_ms=t_up, gate_ms=t_gate, down_ms=t_down, fill2_ms=t_fill2,
        proj_dense_fp8_tps_bf16attn=1000.0 / (non_ffn_bf16 + L * t_dense),
        proj_up50_fp8_tps_bf16attn=1000.0 / (non_ffn_bf16 + L * t_sparse),
        proj_dense_fp8_tps_fp8attn=1000.0 / (non_ffn_fp8_est + L * t_dense),
        proj_up50_fp8_tps_fp8attn=1000.0 / (non_ffn_fp8_est + L * t_sparse),
        theo_dense_fp8_tps_fp8attn=1000.0 / (non_ffn_fp8_est + L * theo_dense_fp8_ms),
        theo_up50_fp8_tps_fp8attn=1000.0 / (non_ffn_fp8_est + L * theo_up50_fp8_ms),
        ffn_speedup_vs_dense_fp8=t_dense / t_sparse,
        traffic_vs_dense_fp8=bytes_up50_fp8 / bytes_dense_fp8,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    )
    data["fp8"] = fp8
    with open(OUT, "w") as f:
        json.dump(data, f, indent=2)
    print(json.dumps(fp8, indent=2))
    print("FP8_SPEED_DONE")


if __name__ == "__main__":
    main()
