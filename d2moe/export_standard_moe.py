"""Export D2MoE-converted models to standard native MoE HuggingFace checkpoints.

Supported target architectures (ZERO engine forking — works in unmodified llama.cpp, LM Studio, Ollama, vLLM, HF):
  1. `afmoe` (`AfmoeForCausalLM`): exact structural match for `Muse-Glimmer-1.5-30B`
     - ISWA 3 sliding (2048) + 1 full attention every 4 layers
     - NoPE on every 4th layer, rope_theta=500000.0 on sliding layers
     - Weightless QK-norm with qk_scale_factor folded into attn_q_norm
     - Attention sigmoid output gate (wqkv_gate) before o_proj
     - Dual pre/post RMSNorms with (1.0 + w) folded
     - Exact embedding bridge: embed_afmoe = rmsnorm_no_scale(embed_glimmer, 1e-5) / sqrt(H)
     - output_multiplier folded into output_norm.weight
     - Native shared_expert + leading_dense_block_count + sigmoid MoE router (route_norm=False)
  2. `qwen3moe` (`Qwen3MoeForCausalLM`): universal target for standard dense models (Qwen3/Llama/SmolLM2),
     natively supported in **Strata**, llama.cpp, LM Studio, Ollama, vLLM, HF.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file


def _rmsnorm_no_scale(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _write_sharded(state: dict[str, torch.Tensor], out_dir: Path, max_shard_bytes: int = 4_500_000_000):
    out_dir.mkdir(parents=True, exist_ok=True)
    # First group keys into shards to know total count
    shards: list[list[str]] = []
    cur: list[str] = []
    cur_b = 0
    for k, v in state.items():
        nb = v.numel() * v.element_size()
        if cur and cur_b + nb > max_shard_bytes:
            shards.append(cur)
            cur = []
            cur_b = 0
        cur.append(k)
        cur_b += nb
    if cur:
        shards.append(cur)

    n_sh = len(shards)
    weight_map: dict[str, str] = {}
    total_bytes = 0
    for si, keys in enumerate(shards, 1):
        fname = f"model-{si:05d}-of-{n_sh:05d}.safetensors" if n_sh > 1 else "model.safetensors"
        d = {}
        for k in keys:
            t = state[k].contiguous()
            d[k] = t
            weight_map[k] = fname
            total_bytes += t.numel() * t.element_size()
        save_file(d, str(out_dir / fname), metadata={"format": "pt"})
        print(f"  wrote {fname} ({len(keys)} tensors)", flush=True)

    if n_sh > 1:
        idx = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))


def _copy_tokenizer_files(src_dir: Path, out_dir: Path):
    for fn in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
        "vocab.json",
        "merges.txt",
    ):
        sp = src_dir / fn
        if sp.exists():
            shutil.copy2(sp, out_dir / fn)


def export_muse_to_afmoe_hf(
    model,
    src_dir: str | Path,
    out_dir: str | Path,
    converted: dict[str, Any] | None = None,
    dense_fallback_cfg: dict[str, Any] | None = None,
    output_norm_scale: float = 0.55,
    output_norm_override: torch.Tensor | None = None,
) -> Path:
    """Export Muse-Glimmer-1.5-30B (dense or D2MoE-converted) to a standard `AfmoeForCausalLM` HF directory."""
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(src_dir)

    tc = model.config.text_config
    lm = model.model.language_model
    L = int(tc.num_hidden_layers)
    H = int(tc.hidden_size)
    N = int(tc.intermediate_size)
    n_q = int(tc.num_attention_heads)
    n_kv = int(tc.num_key_value_heads)
    hd = int(tc.head_dim)
    rms_eps = float(tc.rms_norm_eps)
    qk_scale = float(tc.qk_scale_factor)
    out_mult = float(tc.output_multiplier)
    sw = int(tc.sliding_window)
    rope_theta = float(tc.rope_parameters["rope_theta"]) if getattr(tc, "rope_parameters", None) else 500000.0
    vocab_size = int(tc.vocab_size)

    if converted is not None:
        cfg_m = converted["config"]
        d_exp = int(cfg_m["d_exp"])
        n_shared = int(cfg_m["n_shared"])
        n_experts = int(cfg_m["n_experts"])
        k = int(cfg_m["k"])
        num_dense_layers = int(cfg_m["num_dense_layers"])
        route_scale = float(cfg_m.get("route_scale", 1.0))
        moe_layers = converted["moe_layers"]
    else:
        dc = dense_fallback_cfg or {}
        d_exp = int(dc.get("d_exp", 256))
        n_shared = int(dc.get("n_shared", 14))
        n_experts = int(dc.get("n_experts", 64))
        k = int(dc.get("k", 16))
        num_dense_layers = L
        route_scale = 1.0
        moe_layers = {}

    afmoe_cfg = {
        "architectures": ["AfmoeForCausalLM"],
        "model_type": "afmoe",
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "vocab_size": vocab_size,
        "hidden_size": H,
        "intermediate_size": N,
        "num_hidden_layers": L,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "hidden_act": "silu",
        "max_position_embeddings": int(getattr(tc, "max_position_embeddings", 131072)),
        "rms_norm_eps": rms_eps,
        "tie_word_embeddings": False,
        "attention_dropout": 0.0,
        "rope_theta": rope_theta,
        "sliding_window": sw,
        "layer_types": list(tc.layer_types),
        "global_attn_every_n_layers": 4,
        "mup_enabled": True,
        "num_dense_layers": num_dense_layers,
        "num_experts": n_experts,
        "num_experts_per_tok": k,
        "num_shared_experts": n_shared,
        "moe_intermediate_size": d_exp,
        "route_norm": False,
        "route_scale": route_scale,
        "score_func": "sigmoid",
        "bos_token_id": int(getattr(tc, "bos_token_id", 200000)),
        "eos_token_id": int(getattr(tc, "eos_token_id", 200001)),
        "pad_token_id": int(getattr(tc, "pad_token_id", 200018)),
    }
    (out / "config.json").write_text(json.dumps(afmoe_cfg, indent=2))
    _copy_tokenizer_files(src, out)

    state: dict[str, torch.Tensor] = {}
    # Exact embedding bridge: afmoe multiplies embed by sqrt(H); muse-glimmer applies weightless RMSNorm
    emb_w = lm.embed_tokens.weight.detach().cpu()
    state["model.embed_tokens.weight"] = (_rmsnorm_no_scale(emb_w, rms_eps) / math.sqrt(H)).to(torch.bfloat16)
    # Exact final norm bridge: either use learned output_norm_override (from Stage 3C no-softcap KL)
    # or fold Muse-Glimmer output_multiplier * output_norm_scale (~0.55 approximates softcap=20 linearly)
    if output_norm_override is not None:
        state["model.norm.weight"] = output_norm_override.detach().cpu().to(torch.bfloat16)
    elif converted is not None and converted.get("output_norm") is not None:
        state["model.norm.weight"] = converted["output_norm"].detach().cpu().to(torch.bfloat16)
    else:
        norm_w = lm.norm.weight.detach().cpu().float()
        state["model.norm.weight"] = (norm_w * out_mult * float(output_norm_scale)).to(torch.bfloat16)
    state["lm_head.weight"] = model.lm_head.weight.detach().cpu().to(torch.bfloat16)

    q_norm_w = torch.full((hd,), qk_scale, dtype=torch.float32)
    k_norm_w = torch.ones((hd,), dtype=torch.float32)

    for i in range(L):
        layer = lm.layers[i]
        p = f"model.layers.{i}"
        # Centered RMSNorm -> standard RMSNorm: fold (1.0 + w)
        state[f"{p}.input_layernorm.weight"] = (layer.input_layernorm.weight.detach().cpu().float() + 1.0).to(torch.bfloat16)
        state[f"{p}.post_attention_layernorm.weight"] = (layer.post_attention_layernorm.weight.detach().cpu().float() + 1.0).to(torch.bfloat16)
        state[f"{p}.pre_mlp_layernorm.weight"] = (layer.pre_feedforward_layernorm.weight.detach().cpu().float() + 1.0).to(torch.bfloat16)
        state[f"{p}.post_mlp_layernorm.weight"] = (layer.post_feedforward_layernorm.weight.detach().cpu().float() + 1.0).to(torch.bfloat16)

        sa = layer.self_attn
        state[f"{p}.self_attn.q_proj.weight"] = sa.q_proj.weight.detach().cpu().to(torch.bfloat16)
        state[f"{p}.self_attn.k_proj.weight"] = sa.k_proj.weight.detach().cpu().to(torch.bfloat16)
        state[f"{p}.self_attn.v_proj.weight"] = sa.v_proj.weight.detach().cpu().to(torch.bfloat16)
        state[f"{p}.self_attn.o_proj.weight"] = sa.o_proj.weight.detach().cpu().to(torch.bfloat16)
        state[f"{p}.self_attn.gate_proj.weight"] = sa.gate_proj.weight.detach().cpu().to(torch.bfloat16)
        state[f"{p}.self_attn.q_norm.weight"] = q_norm_w.clone()
        state[f"{p}.self_attn.k_norm.weight"] = k_norm_w.clone()

        if i < num_dense_layers or i not in moe_layers:
            mlp = layer.mlp
            state[f"{p}.mlp.gate_proj.weight"] = mlp.gate_proj.weight.detach().cpu().to(torch.bfloat16)
            state[f"{p}.mlp.up_proj.weight"] = mlp.up_proj.weight.detach().cpu().to(torch.bfloat16)
            state[f"{p}.mlp.down_proj.weight"] = mlp.down_proj.weight.detach().cpu().to(torch.bfloat16)
        else:
            md = moe_layers[i]
            state[f"{p}.mlp.router.gate.weight"] = md["router_w"].cpu().to(torch.bfloat16)
            state[f"{p}.mlp.expert_bias"] = md["expert_bias"].cpu().to(torch.float32)
            state[f"{p}.mlp.shared_experts.gate_proj.weight"] = md["gate_sh"].cpu().to(torch.bfloat16)
            state[f"{p}.mlp.shared_experts.up_proj.weight"] = md["up_sh"].cpu().to(torch.bfloat16)
            state[f"{p}.mlp.shared_experts.down_proj.weight"] = md["down_sh"].cpu().to(torch.bfloat16)
            ge, ue, de = md["gate_exps"], md["up_exps"], md["down_exps"]
            for e in range(n_experts):
                state[f"{p}.mlp.experts.{e}.gate_proj.weight"] = ge[e].cpu().to(torch.bfloat16)
                state[f"{p}.mlp.experts.{e}.up_proj.weight"] = ue[e].cpu().to(torch.bfloat16)
                state[f"{p}.mlp.experts.{e}.down_proj.weight"] = de[e].cpu().to(torch.bfloat16)

    print(f"Writing AfmoeForCausalLM checkpoint ({len(state)} tensors) -> {out}", flush=True)
    _write_sharded(state, out)
    return out


def ensure_gguf_muse_metadata(gguf_path: str | Path, eot_token_id: int = 200008, pre_name: str = "llama4"):
    """Verify (and print) GGUF tokenizer & afmoe metadata after upstream convert_hf_to_gguf.py."""
    import gguf
    r = gguf.GGUFReader(str(gguf_path), "r")
    keys = [
        "general.architecture",
        "afmoe.block_count",
        "afmoe.leading_dense_block_count",
        "afmoe.expert_count",
        "afmoe.expert_used_count",
        "afmoe.expert_shared_count",
        "afmoe.expert_feed_forward_length",
        "afmoe.expert_weights_norm",
        "afmoe.expert_weights_scale",
        "afmoe.attention.sliding_window",
        "tokenizer.ggml.pre",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
    ]
    print(f"=== GGUF metadata check: {gguf_path} ===")
    found = {}
    for k in keys:
        f = r.get_field(k)
        if f is not None:
            try:
                val = f.parts[f.data[-1]]
                if hasattr(val, "tobytes") and f.types[0] == gguf.GGUFValueType.STRING:
                    val = val.tobytes().decode("utf-8", "ignore")
                elif len(val) == 1:
                    val = val[0]
            except Exception:
                val = "<present>"
            found[k] = val
            print(f"  {k} = {val}")
        else:
            print(f"  {k} = <MISSING>")
    return found


def convert_afmoe_hf_to_gguf(
    hf_dir: str | Path,
    out_gguf: str | Path,
    llamacpp_dir: str | Path,
    outtype: str = "bf16",
) -> Path:
    """Convert an exported `AfmoeForCausalLM` HF directory to standard GGUF using unmodified `llama.cpp`.

    Binds `AfmoeModel.set_vocab = MuseGlimmerModel.set_vocab` in-process so Muse-Glimmer's GPT2 BPE
    tokenizer (`tokenizer.json`, `<|eot|>`) is written cleanly instead of SentencePiece, without
    modifying `llama.cpp` source or binaries.
    """
    import sys

    lc = str(Path(llamacpp_dir).resolve())
    gp = str(Path(llamacpp_dir).resolve() / "gguf-py")
    if lc not in sys.path:
        sys.path.insert(0, lc)
    if gp not in sys.path:
        sys.path.insert(0, gp)

    import conversion.afmoe as cam
    import conversion.muse_glimmer as cmg
    import convert_hf_to_gguf

    orig_vocab = cam.AfmoeModel.set_vocab
    orig_argv = sys.argv
    try:
        cam.AfmoeModel.set_vocab = cmg.MuseGlimmerModel.set_vocab
        sys.argv = [
            "convert_hf_to_gguf.py",
            str(hf_dir),
            "--outfile",
            str(out_gguf),
            "--outtype",
            outtype,
        ]
        convert_hf_to_gguf.main()
    finally:
        cam.AfmoeModel.set_vocab = orig_vocab
        sys.argv = orig_argv
    return Path(out_gguf)


def export_dense_to_qwen3moe_hf(
    model,
    src_dir: str | Path,
    out_dir: str | Path,
    moe_layers: dict[int, dict[str, torch.Tensor]],
    d_exp: int,
    n_experts: int,
    k: int,
) -> Path:
    """Export a standard dense Qwen3/Llama-style model into `Qwen3MoeForCausalLM` HF checkpoint.

    `qwen3moe` is natively supported in **Strata**, llama.cpp, LM Studio, Ollama, vLLM, and HF Transformers.
    Note: `qwen3moe` uses softmax routing without a shared expert, so callers pass pure-expert partitions.
    """
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(src_dir)

    cfg = model.config
    L = int(cfg.num_hidden_layers)
    H = int(cfg.hidden_size)
    N = int(cfg.intermediate_size)
    qcfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "torch_dtype": "bfloat16",
        "dtype": "bfloat16",
        "vocab_size": int(cfg.vocab_size),
        "hidden_size": H,
        "intermediate_size": N,
        "moe_intermediate_size": d_exp,
        "num_hidden_layers": L,
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(cfg.num_key_value_heads),
        "head_dim": int(getattr(cfg, "head_dim", H // cfg.num_attention_heads)),
        "hidden_act": getattr(cfg, "hidden_act", "silu"),
        "max_position_embeddings": int(cfg.max_position_embeddings),
        "rms_norm_eps": float(cfg.rms_norm_eps),
        "rope_theta": float(getattr(cfg, "rope_theta", 1000000.0)),
        "tie_word_embeddings": bool(getattr(cfg, "tie_word_embeddings", False)),
        "num_experts": n_experts,
        "num_experts_per_tok": k,
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "bos_token_id": getattr(cfg, "bos_token_id", None),
        "eos_token_id": getattr(cfg, "eos_token_id", 151645),
    }
    (out / "config.json").write_text(json.dumps(qcfg, indent=2))
    _copy_tokenizer_files(src, out)

    state: dict[str, torch.Tensor] = {}
    sd = model.state_dict()
    for name, ten in sd.items():
        if ".mlp." in name:
            continue
        state[name] = ten.detach().cpu().to(torch.bfloat16) if ten.is_floating_point() else ten.detach().cpu()

    for i in range(L):
        p = f"model.layers.{i}.mlp"
        md = moe_layers[i]
        state[f"{p}.gate.weight"] = md["router_w"].cpu().to(torch.bfloat16)
        ge, ue, de = md["gate_exps"], md["up_exps"], md["down_exps"]
        for e in range(n_experts):
            state[f"{p}.experts.{e}.gate_proj.weight"] = ge[e].cpu().to(torch.bfloat16)
            state[f"{p}.experts.{e}.up_proj.weight"] = ue[e].cpu().to(torch.bfloat16)
            state[f"{p}.experts.{e}.down_proj.weight"] = de[e].cpu().to(torch.bfloat16)

    print(f"Writing Qwen3MoeForCausalLM checkpoint ({len(state)} tensors) -> {out}", flush=True)
    _write_sharded(state, out)
    return out
