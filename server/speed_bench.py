"""Real single-token GPU speed benchmark for Muse-Glimmer-1.5-30B:
  1. End-to-end Dense BF16 decode tok/s (batch=1, 256 prompt, 128 gen) and prefill tok/s (2048 prompt).
  2. Real single-layer (T=1, H=6656, N=19968) FFN timings:
     - Dense BF16 FFN (torch F.linear)
     - Dense INT8 FFN (real Triton INT8 matvec, half the bytes of BF16)
     - Real Sparse GPU `upfirst` FFN (real Triton indexed row-gather + packed 2-bit fill, NO masking!):
       active in (0.65, 0.50, 0.35, 0.25), rank=64, cascade=0.25, both BF16 and INT8 weights.
  3. Projected end-to-end GPU decode tok/s = 1000 / (non_ffn_ms + 52 * sparse_ffn_ms), plus CPU AVX-512
     results loaded from neuron_bench_muse_upfirst.jsonl.

Writes /marimo/moe/speed_bench.json (or $D2MOE_ROOT/speed_bench.json).
"""
import gc
import json
import os
import statistics
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = os.environ.get("D2MOE_ROOT", "/marimo/moe")
OUT = os.path.join(ROOT, "speed_bench.json")
H, N, L = 6656, 19968, 52
RANK = 64


# ------------------------------------------------------------------ Triton kernels (T=1 decode)

@triton.jit
def _indexed_dot_bf16_kernel(
    W_ptr, idx_ptr, x_ptr, out_ptr,
    K, n_rows,
    stride_wn, stride_wk,
    BLOCK_K: tl.constexpr,
):
    row_i = tl.program_id(0)
    if row_i >= n_rows:
        return
    r = tl.load(idx_ptr + row_i)
    w_row = W_ptr + r.to(tl.int64) * stride_wn
    acc = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs
        mask = k < K
        w = tl.load(w_row + k * stride_wk, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + k, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(w * x, axis=0)
    tl.store(out_ptr + row_i, acc)


@triton.jit
def _indexed_dot_int8_kernel(
    Wq_ptr, scale_ptr, idx_ptr, x_ptr, out_ptr,
    K, n_rows,
    stride_wn, stride_wk,
    BLOCK_K: tl.constexpr,
):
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
        w = tl.load(w_row + k * stride_wk, mask=mask, other=0).to(tl.float32)
        x = tl.load(x_ptr + k, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(w * x, axis=0)
    tl.store(out_ptr + row_i, acc * sc)


@triton.jit
def _indexed_axpy_bf16_kernel(
    Dt_ptr, idx_ptr, a_ptr, out_ptr,
    H_dim, n_rows,
    stride_dn, stride_dh,
    BLOCK_H: tl.constexpr,
):
    """out[h_block] += sum_{i in 0..n_rows} a[i] * Dt[idx[i], h_block]."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H_dim
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for i in range(0, n_rows):
        r = tl.load(idx_ptr + i)
        a = tl.load(a_ptr + i).to(tl.float32)
        d = tl.load(Dt_ptr + r.to(tl.int64) * stride_dn + offs * stride_dh, mask=mask, other=0.0).to(tl.float32)
        acc += a * d
    tl.store(out_ptr + offs, acc, mask=mask)


@triton.jit
def _indexed_axpy_int8_kernel(
    Dq_ptr, scale_ptr, idx_ptr, a_ptr, out_ptr,
    H_dim, n_rows,
    stride_dn, stride_dh,
    BLOCK_H: tl.constexpr,
):
    """out[h_block] += sum_i (a[i] * scale[idx[i]]) * Dq[idx[i], h_block]."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H_dim
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for i in range(0, n_rows):
        r = tl.load(idx_ptr + i)
        a = tl.load(a_ptr + i).to(tl.float32) * tl.load(scale_ptr + r)
        d = tl.load(Dq_ptr + r.to(tl.int64) * stride_dn + offs * stride_dh, mask=mask, other=0).to(tl.float32)
        acc += a * d
    tl.store(out_ptr + offs, acc, mask=mask)


@triton.jit
def _sparse_down_int8_split_k_kernel(
    Dq_ptr, scale_ptr, idx_ptr, a_ptr, part_ptr,
    H_dim, n_rows, stride_dn, stride_ph,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """2D parallel split-K reduction over active down neurons (high SM occupancy on Blackwell)."""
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
        d = tl.load(Dq_ptr + r.to(tl.int64) * stride_dn + offs, mask=mask, other=0).to(tl.float32)
        acc += a * d
    tl.store(part_ptr + pid_k * stride_ph + offs, acc, mask=mask)


@triton.jit
def _sparse_down_bf16_split_k_kernel(
    Dt_ptr, idx_ptr, a_ptr, part_ptr,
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
        a = tl.load(a_ptr + i).to(tl.float32)
        d = tl.load(Dt_ptr + r.to(tl.int64) * stride_dn + offs, mask=mask, other=0.0).to(tl.float32)
        acc += a * d
    tl.store(part_ptr + pid_k * stride_ph + offs, acc, mask=mask)


@triton.jit
def _int2_fill_split_k_kernel(
    D2_ptr, scale_ptr, idx_ptr, a_ptr, part_ptr,
    H_dim_packed, n_rows, stride_dn, stride_ph,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Packed 2-bit down fill: each byte holds 4 levels in {0,1,2,3} -> {-3,-1,1,3}."""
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
        w0 = ((b & 3) * 2 - 3).to(tl.float32)
        w1 = (((b >> 2) & 3) * 2 - 3).to(tl.float32)
        w2 = (((b >> 4) & 3) * 2 - 3).to(tl.float32)
        w3 = (((b >> 6) & 3) * 2 - 3).to(tl.float32)
        acc0 += a * w0
        acc1 += a * w1
        acc2 += a * w2
        acc3 += a * w3
    base = part_ptr + pid_k * stride_ph + offs * 4
    tl.store(base + 0, acc0, mask=mask)
    tl.store(base + 1, acc1, mask=mask)
    tl.store(base + 2, acc2, mask=mask)
    tl.store(base + 3, acc3, mask=mask)


@triton.jit
def _dense_int8_matvec_kernel(
    Wq_ptr, scale_ptr, x_ptr, out_ptr,
    K, n_rows, stride_wn,
    BLOCK_K: tl.constexpr,
):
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
        w = tl.load(w_row + k, mask=mask, other=0).to(tl.float32)
        x = tl.load(x_ptr + k, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(w * x, axis=0)
    tl.store(out_ptr + row_i, acc * sc)


def cuda_time_ms(fn, warmup=25, rep=150):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(rep):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / rep


def bench_end_to_end_muse():
    import sys
    sys.path.insert(0, "/marimo/D2MoE")
    sys.path.insert(0, "/marimo/D2MoE/server")
    from d2moe.convert import load_model

    model, tok = load_model(f"{ROOT}/base", device="cuda", dtype=torch.bfloat16,
                            lora=f"{ROOT}/lora/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf")
    device = "cuda"
    # Prefill (2048 tokens)
    prompt_long = torch.randint(10, 10000, (1, 2048), device=device)
    with torch.no_grad():
        _ = model(input_ids=prompt_long, use_cache=False)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(3):
            ev0.record()
            _ = model(input_ids=prompt_long, use_cache=False)
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1))
    prefill_ms = statistics.median(times)
    prefill_tps = 2048.0 / (prefill_ms / 1000.0)

    # Decode (batch=1, 256-token prompt, 128 new tokens, use_cache=True)
    prompt_256 = torch.randint(10, 10000, (1, 256), device=device)
    gen_times = []
    with torch.no_grad():
        # warmup
        _ = model.generate(input_ids=prompt_256, max_new_tokens=32, do_sample=False, use_cache=True)
        torch.cuda.synchronize()
        for _ in range(3):
            t0 = time.perf_counter()
            out = model.generate(input_ids=prompt_256, max_new_tokens=128, do_sample=False, use_cache=True)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            n_new = out.shape[1] - 256
            gen_times.append((dt, n_new))
    decode_tps = statistics.median(n / dt for dt, n in gen_times)
    decode_ms_per_tok = 1000.0 / decode_tps

    # Real single-layer dense BF16 FFN time inside the loaded model
    mlp0 = model.model.language_model.layers[0].mlp
    x1 = torch.randn(1, H, device=device, dtype=torch.bfloat16)
    dense_layer_ms = cuda_time_ms(lambda: mlp0(x1), warmup=50, rep=300)
    non_ffn_ms = max(0.0, decode_ms_per_tok - L * dense_layer_ms)

    # Actual VRAM
    vram_gb = torch.cuda.memory_allocated() / 1e9
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    res = dict(
        gpu_name=torch.cuda.get_device_name(0),
        muse_dense_bf16_decode_tps=decode_tps,
        muse_dense_bf16_decode_ms_per_tok=decode_ms_per_tok,
        muse_dense_bf16_prefill_2048_tps=prefill_tps,
        muse_dense_ffn_layer_bf16_ms=dense_layer_ms,
        muse_dense_ffn_total_52_ms=L * dense_layer_ms,
        muse_non_ffn_ms=non_ffn_ms,
        muse_vram_gb=vram_gb,
        muse_peak_gb=peak_gb,
    )
    print("E2E Muse Dense BF16:", json.dumps(res, indent=2), flush=True)
    del model, mlp0, x1
    gc.collect()
    torch.cuda.empty_cache()
    return res


def bench_sparse_gpu_ffn(e2e):
    dev = "cuda"
    torch.manual_seed(0)
    # Allocate one layer of weights in BF16, INT8, and packed INT2
    W_up = torch.randn(N, H, device=dev, dtype=torch.bfloat16) * 0.02
    W_gate = torch.randn(N, H, device=dev, dtype=torch.bfloat16) * 0.02
    W_down_t = torch.randn(N, H, device=dev, dtype=torch.bfloat16) * 0.02  # contiguous per neuron!
    W_up_q = torch.randint(-127, 127, (N, H), device=dev, dtype=torch.int8)
    W_gate_q = torch.randint(-127, 127, (N, H), device=dev, dtype=torch.int8)
    W_down_q = torch.randint(-127, 127, (N, H), device=dev, dtype=torch.int8)
    D2 = torch.randint(0, 255, (N, H // 4), device=dev, dtype=torch.uint8)
    scale_n = torch.full((N,), 0.0005, device=dev, dtype=torch.float32)

    P = torch.randn(RANK, H, device=dev, dtype=torch.bfloat16) * 0.02
    Q = torch.randn(N, RANK, device=dev, dtype=torch.bfloat16) * 0.02
    x = torch.randn(H, device=dev, dtype=torch.bfloat16)
    x_row = x[None]
    all_idx = torch.arange(N, device=dev, dtype=torch.int32)

    out_up = torch.empty(N, device=dev, dtype=torch.float32)
    out_g = torch.empty(N, device=dev, dtype=torch.float32)
    a_buf = torch.randn(N, device=dev, dtype=torch.float32)
    out_h = torch.empty(H, device=dev, dtype=torch.float32)
    BLOCK_K = 1024
    BLOCK_H = 128
    BLOCK_P = 128
    ROWS_PER_SPLIT = 256
    ROWS_PER_SPLIT_INT2 = 512

    # Dense BF16 vs Dense INT8 baselines (single layer T=1)
    def dense_bf16():
        u = F.linear(x_row, W_up)
        g = F.linear(x_row, W_gate)
        a = F.silu(g) * u
        return F.linear(a, W_down_t.T)

    def dense_int8():
        _dense_int8_matvec_kernel[(N,)](W_up_q, scale_n, x, out_up, H, N, W_up_q.stride(0), BLOCK_K=BLOCK_K)
        _dense_int8_matvec_kernel[(N,)](W_gate_q, scale_n, x, out_g, H, N, W_gate_q.stride(0), BLOCK_K=BLOCK_K)
        a_buf.copy_(F.silu(out_g) * out_up)
        n_sk = (N + ROWS_PER_SPLIT - 1) // ROWS_PER_SPLIT
        part = torch.empty((n_sk, H), device=dev, dtype=torch.float32)
        _sparse_down_int8_split_k_kernel[((H + BLOCK_H - 1) // BLOCK_H, n_sk)](
            W_down_q, scale_n, all_idx, a_buf, part, H, N, W_down_q.stride(0), part.stride(0),
            ROWS_PER_PROG=ROWS_PER_SPLIT, BLOCK_H=BLOCK_H
        )
        return part.sum(0)

    t_dense_bf16 = cuda_time_ms(dense_bf16, warmup=30, rep=200)
    # Preallocate split-k buffer for clean timing
    part_full = torch.empty(((N + ROWS_PER_SPLIT - 1) // ROWS_PER_SPLIT, H), device=dev, dtype=torch.float32)

    def dense_int8_prealloc():
        _dense_int8_matvec_kernel[(N,)](W_up_q, scale_n, x, out_up, H, N, W_up_q.stride(0), BLOCK_K=BLOCK_K)
        _dense_int8_matvec_kernel[(N,)](W_gate_q, scale_n, x, out_g, H, N, W_gate_q.stride(0), BLOCK_K=BLOCK_K)
        a = F.silu(out_g) * out_up
        n_sk = (N + ROWS_PER_SPLIT - 1) // ROWS_PER_SPLIT
        _sparse_down_int8_split_k_kernel[((H + BLOCK_H - 1) // BLOCK_H, n_sk)](
            W_down_q, scale_n, all_idx, a, part_full, H, N, W_down_q.stride(0), part_full.stride(0),
            ROWS_PER_PROG=ROWS_PER_SPLIT, BLOCK_H=BLOCK_H
        )
        return part_full.sum(0)

    t_dense_int8 = cuda_time_ms(dense_int8_prealloc, warmup=25, rep=150)
    print(f"Single-layer T=1: dense_bf16={t_dense_bf16:.4f} ms, dense_int8={t_dense_int8:.4f} ms", flush=True)

    # Effective Blackwell bandwidth derived from dense BF16 FFN (3 * N * H * 2 bytes)
    dense_bytes_bf16 = 3 * N * H * 2
    eff_bw_tbs = dense_bytes_bf16 / (t_dense_bf16 * 1e-3) / 1e12
    print(f"Effective BW (dense BF16 FFN): {eff_bw_tbs:.2f} TB/s", flush=True)

    non_ffn = e2e["muse_non_ffn_ms"]
    # Also compute realistic int8 dense E2E projected tok/s
    dense_int8_e2e_tps = 1000.0 / (non_ffn + L * t_dense_int8)

    configs = [
        (0.65, 0.25),
        (0.50, 0.25),
        (0.50, 0.10),
        (0.35, 0.25),
        (0.25, 0.25),
        (0.25, 0.50),
    ]
    rows = []
    for active, cascade in configs:
        n_act = round(active * N)
        n_cand = min(N, round((active + cascade) * N))
        n_skip = N - n_act
        perm = torch.randperm(N, device=dev, dtype=torch.int32)
        idx_cand = perm[:n_cand].sort().values.contiguous()
        idx_act = perm[:n_act].sort().values.contiguous()
        idx_skip = perm[n_act:].sort().values.contiguous()
        a_act = torch.randn(n_act, device=dev, dtype=torch.float32)
        a_skip = torch.randn(n_skip, device=dev, dtype=torch.float32)
        n_sk_act = (n_act + ROWS_PER_SPLIT - 1) // ROWS_PER_SPLIT
        n_sk_skip = (n_skip + ROWS_PER_SPLIT_INT2 - 1) // ROWS_PER_SPLIT_INT2
        part_act = torch.empty((n_sk_act, H), device=dev, dtype=torch.float32)
        part_skip = torch.empty((n_sk_skip, H), device=dev, dtype=torch.float32)
        cand_out = torch.empty(n_cand, device=dev, dtype=torch.float32)

        def router_step():
            z = F.linear(x_row, P)
            g_hat = F.linear(z, Q)
            return g_hat.squeeze(0)

        t_router = cuda_time_ms(router_step, warmup=30, rep=200)
        t_up_bf16 = cuda_time_ms(lambda: F.linear(x_row, W_up), warmup=30, rep=200)
        t_up_int8 = cuda_time_ms(
            lambda: _dense_int8_matvec_kernel[(N,)](W_up_q, scale_n, x, out_up, H, N, W_up_q.stride(0), BLOCK_K=BLOCK_K),
            warmup=25, rep=150
        )
        t_gate_bf16 = cuda_time_ms(
            lambda: _indexed_dot_bf16_kernel[(n_cand,)](W_gate, idx_cand, x, cand_out, H, n_cand, W_gate.stride(0), 1, BLOCK_K=BLOCK_K),
            warmup=25, rep=150
        )
        t_gate_int8 = cuda_time_ms(
            lambda: _indexed_dot_int8_kernel[(n_cand,)](W_gate_q, scale_n, idx_cand, x, cand_out, H, n_cand, W_gate_q.stride(0), 1, BLOCK_K=BLOCK_K),
            warmup=25, rep=150
        )
        t_down_bf16 = cuda_time_ms(
            lambda: _sparse_down_bf16_split_k_kernel[((H + BLOCK_H - 1) // BLOCK_H, n_sk_act)](
                W_down_t, idx_act, a_act, part_act, H, n_act, W_down_t.stride(0), part_act.stride(0),
                ROWS_PER_PROG=ROWS_PER_SPLIT, BLOCK_H=BLOCK_H
            ),
            warmup=25, rep=150
        )
        t_down_int8 = cuda_time_ms(
            lambda: _sparse_down_int8_split_k_kernel[((H + BLOCK_H - 1) // BLOCK_H, n_sk_act)](
                W_down_q, scale_n, idx_act, a_act, part_act, H, n_act, W_down_q.stride(0), part_act.stride(0),
                ROWS_PER_PROG=ROWS_PER_SPLIT, BLOCK_H=BLOCK_H
            ),
            warmup=25, rep=150
        )
        t_fill2 = cuda_time_ms(
            lambda: _int2_fill_split_k_kernel[((H // 4 + BLOCK_P - 1) // BLOCK_P, n_sk_skip)](
                D2, scale_n, idx_skip, a_skip, part_skip, H // 4, n_skip, D2.stride(0), part_skip.stride(0),
                ROWS_PER_PROG=ROWS_PER_SPLIT_INT2, BLOCK_P=BLOCK_P
            ),
            warmup=25, rep=150
        ) if n_skip > 0 else 0.0

        t_sparse_bf16 = t_up_bf16 + t_router + t_gate_bf16 + t_down_bf16 + t_fill2
        t_sparse_int8 = t_up_int8 + t_router + t_gate_int8 + t_down_int8 + t_fill2

        # Theoretical memory-bandwidth projection using measured dense BF16 effective BW
        bytes_bf16 = (N + n_cand + n_act) * H * 2 + n_skip * H * 0.25 + (RANK * H + N * RANK) * 2
        bytes_int8 = (N + n_cand + n_act) * H * 1 + n_skip * H * 0.25 + (RANK * H + N * RANK) * 2
        theo_ffn_bf16_ms = bytes_bf16 / (eff_bw_tbs * 1e12) * 1e3
        theo_ffn_int8_ms = bytes_int8 / (eff_bw_tbs * 1e12) * 1e3

        row = dict(
            active=active, cascade=cascade, n_act=n_act, n_cand=n_cand, n_skip=n_skip,
            router_ms=t_router, up_bf16_ms=t_up_bf16, up_int8_ms=t_up_int8,
            gate_bf16_ms=t_gate_bf16, gate_int8_ms=t_gate_int8,
            down_bf16_ms=t_down_bf16, down_int8_ms=t_down_int8, fill2_ms=t_fill2,
            ffn_bf16_ms=t_sparse_bf16, ffn_int8_ms=t_sparse_int8,
            proj_e2e_bf16_tps=1000.0 / (non_ffn + L * t_sparse_bf16),
            proj_e2e_int8_tps=1000.0 / (non_ffn + L * t_sparse_int8),
            theo_ffn_bf16_ms=theo_ffn_bf16_ms, theo_ffn_int8_ms=theo_ffn_int8_ms,
            theo_e2e_bf16_tps=1000.0 / (non_ffn + L * theo_ffn_bf16_ms),
            theo_e2e_int8_tps=1000.0 / (non_ffn + L * theo_ffn_int8_ms),
            ffn_speedup_bf16_vs_dense_bf16=t_dense_bf16 / t_sparse_bf16,
            ffn_speedup_int8_vs_dense_bf16=t_dense_bf16 / t_sparse_int8,
            ffn_speedup_int8_vs_dense_int8=t_dense_int8 / t_sparse_int8,
            traffic_int8_vs_dense_int8=(N + n_cand + n_act + 0.25 * n_skip) / (3 * N),
        )
        rows.append(row)
        print(f"act={active:.2f} cas={cascade:.2f} | triton bf16={t_sparse_bf16:.3f}ms ({row['proj_e2e_bf16_tps']:.1f} tok/s) "
              f"int8={t_sparse_int8:.3f}ms ({row['proj_e2e_int8_tps']:.1f} tok/s) | "
              f"theo int8={row['theo_e2e_int8_tps']:.1f} tok/s | "
              f"fill2={t_fill2:.3f}ms g8={t_gate_int8:.3f}ms d8={t_down_int8:.3f}ms r={t_router:.3f}ms", flush=True)

    return dict(
        dense_ffn_bf16_layer_ms=t_dense_bf16,
        dense_ffn_int8_layer_ms=t_dense_int8,
        dense_int8_proj_e2e_tps=dense_int8_e2e_tps,
        eff_bw_tbs=eff_bw_tbs,
        sparse_configs=rows,
    )


def load_cpu_engine():
    p = os.path.join(ROOT, "neuron_bench_muse_upfirst.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    e2e = bench_end_to_end_muse()
    ffn = bench_sparse_gpu_ffn(e2e)
    out = dict(e2e=e2e, gpu_ffn=ffn, cpu_engine=load_cpu_engine(), timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {OUT}")
    print("SPEED_DONE")


if __name__ == "__main__":
    main()
