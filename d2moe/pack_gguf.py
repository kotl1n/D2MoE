"""Convert Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf layer-by-layer into a D2MoE streaming pack.

Low-RAM streaming converter (< 2 GB RAM peak):
  - Attention, norms, embed_tokens, lm_head -> non_ffn/ (int8 + fp32 per-row scale; norms in bf16)
  - Per-layer FFN (52 layers):
      up.i8 / up.scale            (N, H) int8 + (N,) fp32
      gate.i8 / gate.scale        (N, H) int8 + (N,) fp32
      down_t.i8 / down_t.scale    (N, H) int8 (transposed: neuron-major rows for fast pread!)
      down_t.i4 / down_t.i4_scale (N, H//2) uint8 packed symmetric 4-bit ({-8..7}) + (N,) fp32

Usage:
    python -m d2moe.pack_gguf path/to/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf \
        --src-dir models/muse-uncensored-src \
        --out models/muse-glimmer-d2moe-pack
"""
import argparse
import json
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np


GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_BF16 = 30

# Map GGUF per-block tensor names -> HF MuseGlimmerTextModel names
NON_FFN_MAP = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_gate": "self_attn.gate_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "ffn_norm": "pre_feedforward_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
}


def parse_gguf_header(f):
    u = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]
    s = lambda: f.read(u("Q")).decode("utf-8")
    fmts = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et, n = u("I"), u("Q")
            return [val(et) for _ in range(n)]
        return u(fmts[t])

    magic = f.read(4)
    if magic != b"GGUF":
        raise ValueError(f"Bad GGUF magic: {magic!r}")
    ver = u("I")
    nt, nk = u("Q"), u("Q")
    meta = {s(): val(u("I")) for _ in range(nk)}
    infos = {}
    for _ in range(nt):
        name = s()
        nd = u("I")
        ne = [u("Q") for _ in range(nd)]
        typ = u("I")
        off = u("Q")
        infos[name] = (ne, typ, off)
    align = meta.get("general.alignment", 32)
    base = (f.tell() + align - 1) // align * align
    return meta, infos, base


def read_q8_0_as_f32_or_i8(f, base, info, row_major_i8=True):
    """Read a 2D GGML Q8_0 tensor (shape PyTorch = (ne[1], ne[0])).

    If row_major_i8=True, returns (q_i8 [rows, cols], scale [rows] fp32) quantized per-row.
    Otherwise returns dequantized fp32 [rows, cols].
    """
    ne, typ, off = info
    cols, rows = int(ne[0]), int(ne[1])
    if typ != GGML_Q8_0:
        raise ValueError(f"Expected Q8_0 (8), got {typ}")
    assert cols % 32 == 0, f"cols={cols} not multiple of 32"
    n_blocks = rows * (cols // 32)
    nbytes = n_blocks * 34
    f.seek(base + off)
    raw = np.frombuffer(f.read(nbytes), dtype=np.uint8).reshape(rows, cols // 32, 34)
    scales = raw[:, :, :2].copy().view(np.float16).reshape(rows, cols // 32).astype(np.float32)
    qs = raw[:, :, 2:].view(np.int8).reshape(rows, cols // 32, 32)
    if not row_major_i8:
        out = (qs.astype(np.float32) * scales[:, :, None]).reshape(rows, cols)
        return out
    # Dequantize in chunks to keep memory tiny, then re-quantize cleanly per row (matches D2MoE int8_!)
    q_out = np.empty((rows, cols), dtype=np.int8)
    s_out = np.empty((rows,), dtype=np.float32)
    chunk = 1024
    for r0 in range(0, rows, chunk):
        r1 = min(rows, r0 + chunk)
        w = (qs[r0:r1].astype(np.float32) * scales[r0:r1, :, None]).reshape(r1 - r0, cols)
        mx = np.maximum(np.abs(w).max(axis=1), 1e-12)
        sc = mx / 127.0
        q_out[r0:r1] = np.clip(np.rint(w / sc[:, None]), -127, 127).astype(np.int8)
        s_out[r0:r1] = sc
    return q_out, s_out


def read_vec_f32(f, base, info):
    ne, typ, off = info
    n = int(np.prod(ne))
    f.seek(base + off)
    if typ == GGML_F32:
        return np.frombuffer(f.read(n * 4), dtype=np.float32).copy()
    if typ == GGML_F16:
        return np.frombuffer(f.read(n * 2), dtype=np.float16).astype(np.float32).copy()
    raise ValueError(f"Unsupported vec type {typ}")


def pack_down_i8_and_i4_transposed(f, base, info):
    """Read GGUF ffn_down [H, N] Q8_0 (PyTorch shape) and transpose to neuron-major [N, H] int8 + packed int4."""
    ne, typ, off = info
    # GGUF ne = [N, H] -> PyTorch shape (H, N)
    N, H = int(ne[0]), int(ne[1])
    assert N % 32 == 0 and H % 2 == 0
    f.seek(base + off)
    raw = np.frombuffer(f.read(H * (N // 32) * 34), dtype=np.uint8).reshape(H, N // 32, 34)
    # Unpack scales + int8 blocks into float32 (H, N) in chunks of H rows -> write into (N, H) int8
    # Actually 6656 * 19968 * 1B = 133 MB; fp32 is 532 MB -> fits trivially in RAM!
    scales = raw[:, :, :2].copy().view(np.float16).reshape(H, N // 32).astype(np.float32)
    qs = raw[:, :, 2:].view(np.int8).reshape(H, N // 32, 32)
    w_t = np.empty((N, H), dtype=np.float32)
    chunk_h = 512
    for h0 in range(0, H, chunk_h):
        h1 = min(H, h0 + chunk_h)
        blk = (qs[h0:h1].astype(np.float32) * scales[h0:h1, :, None]).reshape(h1 - h0, N)
        w_t[:, h0:h1] = blk.T

    # Per-neuron symmetric int8 (matching D2MoE!)
    mx = np.maximum(np.abs(w_t).max(axis=1), 1e-12)
    sc8 = mx / 127.0
    dn_i8 = np.clip(np.rint(w_t / sc8[:, None]), -127, 127).astype(np.int8)

    # Per-neuron symmetric packed int4: {-8..7} shifted by +8 -> [0..15], 2 weights per uint8
    sc4 = mx / 7.0
    q4 = np.clip(np.rint(w_t / sc4[:, None]), -8, 7).astype(np.int32) + 8
    dn_i4 = ((q4[:, 0::2] & 15) | ((q4[:, 1::2] & 15) << 4)).astype(np.uint8)
    return dn_i8, sc8.astype(np.float32), dn_i4, sc4.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", help="Path to Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf")
    ap.add_argument("--src-dir", required=True, help="Dir with config.json, tokenizer.json, chat_template.jinja")
    ap.add_argument("--out", required=True, help="Output D2MoE streaming pack directory")
    ap.add_argument("--keep-gguf", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    non_ffn_dir = out / "non_ffn"
    ffn_dir = out / "ffn"
    non_ffn_dir.mkdir(parents=True, exist_ok=True)
    ffn_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer/config files
    src_dir = Path(args.src_dir)
    for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if (src_dir / fn).exists():
            shutil.copy2(src_dir / fn, out / fn)

    with open(args.gguf, "rb") as f:
        meta, infos, base = parse_gguf_header(f)
        n_layers = int(meta["muse-glimmer.block_count"])
        H = int(meta["muse-glimmer.embedding_length"])
        N = int(meta["muse-glimmer.feed_forward_length"])
        print(f"Packing Muse-Glimmer Q8_0: layers={n_layers} H={H} N={N} tensors={len(infos)}", flush=True)

        index = {"layers": n_layers, "H": H, "N": N, "arch": meta.get("general.architecture"), "non_ffn": {}}

        def save_i8(tag, q, sc):
            q_p = non_ffn_dir / f"{tag}.i8"
            s_p = non_ffn_dir / f"{tag}.scale"
            q.tofile(q_p)
            sc.tofile(s_p)
            index["non_ffn"][tag] = {"kind": "i8", "shape": list(q.shape)}

        def save_vec(tag, v):
            v_p = non_ffn_dir / f"{tag}.f32"
            v.tofile(v_p)
            index["non_ffn"][tag] = {"kind": "f32", "shape": list(v.shape)}

        # Non-block weights
        print("Packing embed_tokens, lm_head, output_norm...", flush=True)
        q, sc = read_q8_0_as_f32_or_i8(f, base, infos["token_embd.weight"])
        save_i8("embed_tokens", q, sc)
        del q, sc
        q, sc = read_q8_0_as_f32_or_i8(f, base, infos["output.weight"])
        save_i8("lm_head", q, sc)
        del q, sc
        save_vec("norm", read_vec_f32(f, base, infos["output_norm.weight"]))

        # Per-layer weights
        for i in range(n_layers):
            lt0 = time.time()
            # 1) Attention + norms -> non_ffn/
            for gname, hname in NON_FFN_MAP.items():
                key = f"blk.{i}.{gname}.weight"
                info = infos[key]
                tag = f"L{i:02d}.{hname}"
                if info[1] == GGML_Q8_0:
                    q, sc = read_q8_0_as_f32_or_i8(f, base, info)
                    save_i8(tag, q, sc)
                    del q, sc
                else:
                    save_vec(tag, read_vec_f32(f, base, info))

            # 2) FFN -> ffn/L{i:02d}/
            ld = ffn_dir / f"L{i:02d}"
            ld.mkdir(exist_ok=True)
            for proj in ("up", "gate"):
                q, sc = read_q8_0_as_f32_or_i8(f, base, infos[f"blk.{i}.ffn_{proj}.weight"])
                q.tofile(ld / f"{proj}.i8")
                sc.tofile(ld / f"{proj}.scale")
                del q, sc
            dn_i8, sc8, dn_i4, sc4 = pack_down_i8_and_i4_transposed(f, base, infos[f"blk.{i}.ffn_down.weight"])
            dn_i8.tofile(ld / "down_t.i8")
            sc8.tofile(ld / "down_t.scale")
            dn_i4.tofile(ld / "down_t.i4")
            sc4.tofile(ld / "down_t.i4_scale")
            del dn_i8, sc8, dn_i4, sc4

            if i % 8 == 0 or i == n_layers - 1:
                print(f"  layer {i:2d}/{n_layers-1} packed ({time.time()-lt0:.2f}s, total {time.time()-t0:.1f}s)", flush=True)

    (out / "pack_index.json").write_text(json.dumps(index, indent=2))
    total_gb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9
    print(f"DONE packing to {out} ({total_gb:.2f} GB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
