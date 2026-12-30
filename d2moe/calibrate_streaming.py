"""Calibrate compact rank-64 upfirst routers directly from a D2MoE streaming pack (low VRAM!).

Runs layer-by-layer on RTX 4060 (8 GB VRAM): only 1 FFN layer is on GPU at a time!
Saves `routers_r64.pt` (~187 MB total across 52 layers) compatible with `d2moe.serve_streaming`.

Usage:
    python -m d2moe.calibrate_streaming models/muse-glimmer-d2moe-pack \
        --out models/muse-glimmer-d2moe-pack/routers_r64.pt \
        --rank 64 --chunks 12 --length 256
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .serve_streaming import D2MoEStreamingEngine, centered_rmsnorm


CALIB_SNIPPETS = [
    # English technical + prose
    "Mixture-of-Experts models activate only a sparse subset of feed-forward neurons per token, "
    "reducing memory bandwidth pressure during autoregressive decoding on consumer GPUs.",
    "In linear algebra, singular value decomposition factors any real matrix into orthogonal "
    "left and right bases weighted by non-negative singular values ordered from largest to smallest.",
    "A distributed consensus protocol must maintain safety even under asynchronous network delays, "
    "packet reordering, and sudden crashes of a minority of replicas.",
    # Russian technical + prose
    "Разреженная маршрутизация нейронов в слоях SwiGLU позволяет существенно снизить объём чтения "
    "весов из памяти видеокарты и с NVMe-накопителя без дополнительного градиентного обучения.",
    "Чтобы правильно оценить пропускную способность системы при генерации по одному токену, "
    "нужно измерять не теоретические FLOPS, а реальные байты, передаваемые из HBM или PCIe.",
    "Архитектура с чередованием скользящего окна внимания и глобальных слоёв без позиционного "
    "кодирования резко сокращает размер KV-кэша на длинном контексте в восемь тысяч токенов.",
    # Python code
    "def merge_intervals(intervals):\n    intervals = sorted(intervals)\n    out = []\n"
    "    for s, e in intervals:\n        if out and s <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], e))\n"
    "        else:\n            out.append((s, e))\n    return out\n",
    "class TTLCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.data = {}\n"
    "    def get(self, k, now):\n        item = self.data.get(k)\n        if not item or item[1] <= now:\n"
    "            self.data.pop(k, None)\n            return None\n        return item[0]\n",
    "SELECT event_type, user_id, SUM(amount) AS total\nFROM events\nGROUP BY event_type, user_id\n"
    "HAVING COUNT(DISTINCT event_date) >= 2\nORDER BY event_type, total DESC, user_id ASC;\n",
]


@torch.no_grad()
def fit_layer_upfirst_router(X_all: torch.Tensor, W_gate_i8: torch.Tensor, gate_sc: torch.Tensor,
                             W_down_t_i8: torch.Tensor, down_sc: torch.Tensor,
                             m_act: torch.Tensor, rank: int = 64):
    """Exact closed-form rank-r sketch of `gate(x)` in the input metric `Cin = (1/T) X^T X` via economy SVD."""
    dev = W_gate_i8.device
    T, H = X_all.shape
    N = W_gate_i8.shape[0]
    # Exact economy SVD of X / sqrt(T) on GPU — 100x faster than full (H x H) eigh!
    Xc = (X_all.float() / (max(T, 1) ** 0.5)).to(dev)
    _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    del Xc
    k_in = min(512, S.shape[0], H)
    sqrt_lam = S[:k_in].clamp_min(1e-6)
    V = Vh[:k_in].T
    del S, Vh
    W_sqrt = V * sqrt_lam[None, :]  # (H, k_in)

    # Compute exact gate projection onto whitened basis in chunks (fits easily in 8 GB VRAM)
    N = W_gate_i8.shape[0]
    B = torch.empty((N, k_in), device=dev, dtype=torch.float32)
    chunk = 4096
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        wg = W_gate_i8[r0:r1].float() * gate_sc[r0:r1][:, None]
        B[r0:r1] = wg @ W_sqrt

    # Exact total variance of gate under C (on top k_in subspace; add tiny residual floor)
    tv_sub = B.pow(2).sum(1)
    # SVD of B in input subspace: B^T B is only k_in x k_in (512x512 = 1 MB!)
    BtB = B.T @ B
    sv2, U_in = torch.linalg.eigh(BtB)
    U_r = U_in[:, -rank:]  # (k_in, rank)
    Q = (B @ U_r).to(torch.float16).cpu()  # (N, rank)
    # P maps x -> z = P x such that Q z ~ W_gate x in the Cin metric:
    # Since x ~ V sqrt(lam) alpha, alpha = diag(1/sqrt(lam)) V^T x -> P = U_r^T diag(1/sqrt(lam)) V^T
    inv_sqrt = (1.0 / sqrt_lam.clamp_min(1e-6))
    P = (U_r.T * inv_sqrt[None, :]) @ V.T  # (rank, H)
    vg = (tv_sub - (Q.to(dev).float().pow(2).sum(1))).clamp_min(1e-6).cpu()

    # Exact column L2 norms of down_proj
    dn = torch.empty(N, device=dev, dtype=torch.float32)
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        wd = W_down_t_i8[r0:r1].float() * down_sc[r0:r1][:, None]
        dn[r0:r1] = wd.norm(dim=1)

    return dict(
        P=P.to(torch.float16).cpu(),
        Q=Q,
        vg=vg.to(torch.float16),
        m=m_act.to(torch.float16).cpu(),
        dn=dn.to(torch.float16).cpu(),
    )


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--text", nargs="*", default=[])
    ap.add_argument("--length", type=int, default=256)
    args = ap.parse_args()

    t0 = time.time()
    eng = D2MoEStreamingEngine(args.pack_dir, routers_path=None, active=1.0, ctx_len=max(1024, args.length),
                               keep_fill4_ram=False)
    tok = eng.tok
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

    texts = list(CALIB_SNIPPETS)
    for p in args.text:
        texts.append(Path(p).read_text(errors="ignore")[:80000])
    # Pack into token chunks
    rows = []
    for txt in texts:
        ids = tok(txt, add_special_tokens=False).input_ids
        if len(ids) >= 32:
            rows.append(torch.tensor([bos] + ids[: args.length - 1], dtype=torch.long))
    print(f"Calibrating {eng.L} layers on {len(rows)} chunks (rank={args.rank})...", flush=True)

    # Propagate hidden states layer-by-layer (each FFN file is read from disk ONLY ONCE!)
    hiddens = [eng._embed(r[None]) for r in rows]
    routers = []
    nbytes = eng.N * eng.H

    for i in range(eng.L):
        lt0 = time.time()
        nf = eng.layers_nf[i]
        fd = eng.ffn_fds[i]

        # Stream FFN layer i once via O_DIRECT into pinned host buffers
        up_src = eng._read_mat_to_buf(i, "up", eng._pbuf_up[0])
        eng._g_up.copy_(up_src)
        gate_src = eng._read_mat_to_buf(i, "gate", eng._pbuf_gate)
        eng._g_rows.copy_(gate_src)
        g_gate = eng._g_rows  # reuse preallocated VRAM slot!

        x_list = []
        m_act = torch.zeros((eng.N,), device=eng.dev, dtype=torch.float64)
        n_tok = 0

        # Attention + FFN input stats + FFN output update
        mid_states = []
        acts_list = []
        for bi, x in enumerate(hiddens):
            res = x
            h = centered_rmsnorm(x, nf["in_norm"], eng.rms_eps)
            h = eng._attention(i, h, 0)
            h = centered_rmsnorm(h, nf["pa_norm"], eng.post_eps)
            x2 = res + h
            xf_in = centered_rmsnorm(x2, nf["pf_norm"], eng.rms_eps)
            mid_states.append(x2)

            xf = xf_in.reshape(-1, eng.H).float()
            x_list.append(xf.to(torch.float16).cpu())
            # exact up & gate
            u = torch.empty((xf.shape[0], eng.N), device=eng.dev, dtype=torch.float32)
            g = torch.empty((xf.shape[0], eng.N), device=eng.dev, dtype=torch.float32)
            chunk = 4096
            for r0 in range(0, eng.N, chunk):
                r1 = min(eng.N, r0 + chunk)
                wu = eng._g_up[r0:r1].float() * fd["up_sc"][r0:r1][:, None]
                wg = g_gate[r0:r1].float() * fd["gate_sc"][r0:r1][:, None]
                u[:, r0:r1] = xf @ wu.T
                g[:, r0:r1] = xf @ wg.T
            a = F.silu(g) * u
            m_act += a.sum(0, dtype=torch.float64)
            n_tok += xf.shape[0]
            acts_list.append(a.to(eng.dtype).cpu())

        X_all = torch.cat(x_list, dim=0)
        del x_list
        m_mean = (m_act / max(n_tok, 1)).float()

        # Free GPU staging of `up` & keep `g_gate` / `g_down` cleanly without duplication
        down_src = eng._read_mat_to_buf(i, "down", eng._pbuf_down)
        eng._g_up.copy_(down_src)
        g_down = eng._g_up  # reuse _g_up VRAM slot instead of allocating another 133 MB!

        rt = fit_layer_upfirst_router(X_all, g_gate, fd["gate_sc"], g_down, fd["down_sc"], m_mean, rank=args.rank)
        routers.append(rt)

        # Advance hiddens
        new_hiddens = []
        for x2, a_cpu in zip(mid_states, acts_list):
            a = a_cpu.to(eng.dev, dtype=torch.float32) * fd["down_sc"]
            out = torch.zeros((a.shape[0], eng.H), device=eng.dev, dtype=eng.dtype)
            chunk = 4096
            for r0 in range(0, eng.N, chunk):
                r1 = min(eng.N, r0 + chunk)
                out.addmm_(a[:, r0:r1].to(eng.dtype), g_down[r0:r1].to(eng.dtype))
            out = centered_rmsnorm(out.to(eng.dtype).reshape_as(x2), nf["pof_norm"], eng.post_eps)
            new_hiddens.append(x2 + out)
        hiddens = new_hiddens
        del X_all, acts_list, mid_states
        torch.cuda.empty_cache()
        if i % 4 == 0 or i == eng.L - 1:
            print(f"  layer {i:2d}/{eng.L-1}: router fitted ({time.time()-lt0:.2f}s, total {time.time()-t0:.1f}s)", flush=True)

    out_p = Path(args.out)
    torch.save({"routers": routers, "rank": args.rank, "budgets": {}}, out_p)
    print(f"Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
