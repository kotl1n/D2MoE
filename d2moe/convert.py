"""Convert a dense Llama/Qwen-like model into neuron-routed (MoE) form: calibration only, no training.

    python -m d2moe.convert MODEL_DIR --text a.txt b.txt --out model.d2moe.pt [--budgets 0.65 0.5]

The result holds, per layer, the router (low-rank sketch of the FFN input), the calibration means, the basis
for the compensation of skipped neurons and (with --budgets) per-token coverage thresholds for each layer.
The model's weights are not changed.
"""
import argparse

import torch
import torch.nn.functional as F

from . import blocks as B


def decoder(model):
    """The module of `model` that holds the transformer layers of the language model."""
    for path in ("model.language_model", "model", "language_model", ""):
        m = model
        for part in filter(None, path.split(".")):
            m = getattr(m, part, None)
            if m is None:
                break
        if m is not None and hasattr(m, "layers"):
            return m
    raise ValueError("cannot find the decoder layers")


def mlps_of(model):
    return [layer.mlp for layer in decoder(model).layers]


def token_chunks(tokenizer, files, n, length=384):
    """`n` chunks of `length` tokens spread evenly over the given text files."""
    per_file, out = -(-n // len(files)), []
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    for path in files:
        ids = tokenizer(open(path, errors="ignore").read(2_000_000), add_special_tokens=False).input_ids
        step = max(length - 1, len(ids) // per_file)
        out += [[bos] + ids[i:i + length - 1] for i in range(0, len(ids) - length + 2, step)][:per_file]
    if len(out) < n:
        raise ValueError(f"calibration text gives only {len(out)} chunks of {length} tokens, need {n}")
    return torch.tensor(out[:n])


@torch.no_grad()
def calibrate(model, batches, rank=512, tail=256, core_frac=0.13, sample=4096, mixture=0, inner=1024,
              inputs=16000, log=None):
    """One pass over `batches` (token id rows), then closed-form routers for every layer.
    mixture=k also fits `k` local routers of the same rank per layer (one per cluster of tokens)."""
    base, mlps = decoder(model), mlps_of(model)
    dev = mlps[0].down_proj.weight.device
    hidden = mlps[0].down_proj.weight.shape[0]
    inner = min(max(inner, rank), hidden)
    stats = B.collect_stats(lambda row: base(input_ids=row[None].to(dev), use_cache=False), mlps, batches,
                            sample=sample, inputs=inputs if mixture else 0)
    art = dict(routers=[], bases=[], layouts=[], rank=rank, tail=tail, budgets={})
    if mixture:
        art["mixture"] = []
    for i, (m, s) in enumerate(zip(mlps, stats)):
        router = B.fit_sketch_router(m, s, inner if mixture else rank)
        if mixture:
            art["mixture"].append(B.fit_mixture_router(m, s["x"], router, k=mixture, rank=rank, inner=inner))
            router = dict(router, P=router["P"][-rank:].clone(), Q=router["Q"][:, -rank:].clone())
        art["routers"].append(router)
        art["bases"].append(B.output_basis(s, dev, tail))
        art["layouts"].append(B.make_layout(s, 1, core_frac, "cpu"))
        stats[i] = None
        if log:
            log(f"layer {i}: routers fitted")
    return art


def patch(model, art, active=0.65, rank=None, cascade=None, eps=None, only=None, beta=None, router=None,
          fill=None):
    """Context manager that runs the model's FFNs sparsely. `active` is the share of neurons per token;
    a budget computed by `allocate` for this share is used when present, else every layer gets the same.
    router: 'upfirst' (default: exact `up` for every neuron, the gate estimated from the sketch or the local
    sketches), 'sketch' (both estimated from one basis per layer) or 'mixture' (both from local bases).
    fill: how skipped neurons are accounted for: 'int2' / 'int4' (their estimated activations through a
    low-bit copy of down; default for 'upfirst'), 'tail' (low-rank output basis) or 'none' (their means).
    cascade: extra share of neurons whose gate is computed exactly; beta: see BlockPatch."""
    router = router or "upfirst"
    up = router == "upfirst"
    fill = fill or ("int2" if up else "tail")
    cascade = (0.25 if up else 0.1) if cascade is None else cascade
    beta = (0.1 if up and fill.startswith("int") else 1.0) if beta is None else beta
    layouts = art["layouts"]
    if router == "upfirst":                   # exact `up` ranks well by itself: an always-on core only wastes budget
        n = layouts[0]["n_core"] + layouts[0]["n_blocks"]
        layouts = [dict(perm=torch.arange(n), n_core=0, n_blocks=n, block=1)] * len(layouts)
    n_core, n_rest = layouts[0]["n_core"], layouts[0]["n_blocks"]
    if eps is None:
        eps = art.get("budgets", {}).get(f"{active:g}")
    frac = max(0.0, min(1.0, (active * (n_core + n_rest) - n_core) / n_rest))
    routers = art["mixture"] if router != "sketch" and "mixture" in art else art["routers"]
    return B.BlockPatch(mlps_of(model), layouts, routers, bases=art["bases"], name="n1", router=router,
                        rank=rank or art["rank"], comp=fill, tail=art["tail"], frac=frac, eps=eps,
                        cascade=cascade, only=only, beta=beta)


@torch.no_grad()
def log_probs(model, rows):
    dev = next(model.parameters()).device
    return [F.log_softmax(model(input_ids=r[None].to(dev), use_cache=False).logits[0].float(), -1) for r in rows]


@torch.no_grad()
def kl(model, rows, reference):
    """(mean KL(reference || model), share of equal top-1 predictions) over all positions of `rows`."""
    total = same = count = 0
    for lp, ref in zip(log_probs(model, rows), reference):
        total += (ref.exp() * (ref - lp)).sum().item()
        same += (lp.argmax(-1) == ref.argmax(-1)).sum().item()
        count += len(lp)
    return total / count, same / count


@torch.no_grad()
def allocate(model, art, rows, targets, grid=(0.6, 0.45, 0.3, 0.15, 0.05, 0.015, 0.004), log=print, **how):
    """Per-layer coverage thresholds: greedy trade of each layer's share of neurons against the KL it causes."""
    mlps = mlps_of(model)
    reference = log_probs(model, rows)
    sens = []
    for i in range(len(mlps)):
        row = []
        for e in grid:
            p = patch(model, art, eps=[e if j == i else 0.0 for j in range(len(mlps))], only={i}, **how)
            with p:
                k, _ = kl(model, rows, reference)
            row.append((sum(p.used) / len(p.used), k))
        sens.append(row)
        if log:
            log(f"layer {i}: share of neurons -> KL " + " ".join(f"{u:.2f}:{k:.4f}" for u, k in row))
    for target in targets:
        lo, hi = 1e-9, 1e3
        for _ in range(70):
            lam = (lo * hi) ** 0.5
            chosen = [min([(1.0, 0.0, 0.0)] + [(u, k, e) for (u, k), e in zip(row, grid)],
                          key=lambda c: c[1] + lam * c[0]) for row in sens]
            if sum(c[0] for c in chosen) / len(chosen) > target:
                lo = lam
            else:
                hi = lam
        art["budgets"][f"{target:g}"] = [c[2] for c in chosen]
    return art


def _apply_gguf_lora(model, lora_path):
    """Apply a GGUF LoRA adapter (F32/F16/BF16) in-place to the language model weights."""
    import struct
    import numpy as np

    lora_map = {
        "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj", "attn_gate": "self_attn.gate_proj",
        "ffn_up": "mlp.up_proj", "ffn_gate": "mlp.gate_proj", "ffn_down": "mlp.down_proj",
    }
    fmts = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(lora_path, "rb") as f:
        u = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]
        s = lambda: f.read(u("Q")).decode()

        def val(t):
            if t == 8:
                return s()
            if t == 9:
                et, n = u("I"), u("Q")
                return [val(et) for _ in range(n)]
            return u(fmts[t])

        assert f.read(4) == b"GGUF"
        u("I")
        nt, nk = u("Q"), u("Q")
        meta = {s(): val(u("I")) for _ in range(nk)}
        infos = []
        for _ in range(nt):
            name = s()
            nd = u("I")
            shape = [u("Q") for _ in range(nd)]
            infos.append((name, shape, u("I"), u("Q")))
        align = meta.get("general.alignment", 32)
        base_off = (f.tell() + align - 1) // align * align
        tensors = {}
        for name, shape, typ, off in infos:
            f.seek(base_off + off)
            dt = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}[typ]
            n = int(np.prod(shape))
            buf = bytearray(f.read(n * (4 if typ == 0 else 2)))
            tensors[name] = torch.frombuffer(buf, dtype=dt).reshape(shape[::-1])

    tm = decoder(model)
    head = getattr(model, "lm_head", None)
    alpha = meta.get("adapter.lora.alpha")
    done, skipped = 0, []
    for name in [k for k in tensors if k.endswith(".lora_a")]:
        A, B_t = tensors[name].float(), tensors[name.replace(".lora_a", ".lora_b")].float()
        key = name[: -len(".weight.lora_a")]
        if key.startswith("blk."):
            _, n, mod = key.split(".")
            if mod not in lora_map:
                skipped.append(name)
                continue
            W = tm.get_submodule(f"layers.{n}.{lora_map[mod]}").weight
        elif key == "token_embd":
            W = tm.embed_tokens.weight
        elif key == "output" and head is not None:
            W = head.weight
        else:
            skipped.append(name)
            continue
        A, B_t = A.to(W.device), B_t.to(W.device)
        scale = (alpha / A.shape[0]) if alpha else 1.0
        delta = scale * (A @ B_t.T) if key == "token_embd" else scale * (B_t @ A)
        assert delta.shape == W.shape, (name, delta.shape, W.shape)
        W.data += delta.to(W.dtype)
        done += 1
    if skipped:
        raise ValueError(f"Unmapped LoRA tensors: {skipped}")
    print(f"LoRA applied to {done} tensors (alpha={alpha})")


def _offload_vision(model):
    """Drop vision/multimodal submodules for text-only conversion/inference so `model.device` stays on CUDA."""
    inner = getattr(model, "model", None)
    if inner is None:
        return
    for name in ("visual", "vision_tower", "vision_model", "vision_adapter", "vision_projection",
                 "multi_modal_projector", "mm_projector", "perception_emb_norm"):
        if getattr(inner, name, None) is not None:
            setattr(inner, name, None)


def quantize_ffn_int8(model):
    """Quantize all FFN weights in-place (per-row gate/up, per-column down) to simulated symmetric int8."""
    def int8_(W, dim):
        scale = W.abs().amax(dim, keepdim=True).clamp_min(1e-12) / 127
        return (W / scale).round() * scale

    with torch.no_grad():
        for m in mlps_of(model):
            for w, dim in ((m.gate_proj.weight, 1), (m.up_proj.weight, 1), (m.down_proj.weight, 0)):
                w.copy_(int8_(w.float(), dim).to(w.dtype))


def load_model(path, device=None, dtype=None, lora=None):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.bfloat16 if device != "cpu" else torch.float32)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map="cpu", attn_implementation="sdpa")
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, device_map="cpu", attn_implementation="sdpa")
    if lora:
        _apply_gguf_lora(model, lora)
    if device != "cpu" and hasattr(model, "model") and hasattr(model.model, "language_model"):
        model.model.language_model.to(device)
        if hasattr(model, "lm_head"):
            model.lm_head.to(device)
        _offload_vision(model)
    else:
        model.to(device)
    model.eval().requires_grad_(False)
    return model, AutoTokenizer.from_pretrained(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--text", nargs="+", required=True, help="calibration text files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=64)
    ap.add_argument("--length", type=int, default=384)
    ap.add_argument("--rank", type=int, default=64, help="router rank (at most the hidden size)")
    ap.add_argument("--mixture", type=int, default=0, help="local routers per layer (one per token cluster), 0: one")
    ap.add_argument("--tail", type=int, default=256)
    ap.add_argument("--budgets", type=float, nargs="*", default=[], help="shares of neurons to allocate per layer for")
    args = ap.parse_args()
    model, tok = load_model(args.model)
    ids = token_chunks(tok, args.text, args.chunks + 4, args.length)
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))
    art = calibrate(model, ids[order[4:]], rank=args.rank, tail=args.tail, mixture=args.mixture, log=print)
    if args.budgets:
        allocate(model, art, ids[order[:4]], args.budgets)
    torch.save(art, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
