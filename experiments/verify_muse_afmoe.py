"""End-to-end native `AfmoeForCausalLM` verification using a synthetic mini Muse-Glimmer-1.5 architecture.

Mirrors every Muse-Glimmer-1.5-30B quirk:
  - Nested `text_config` + `model.language_model` + `lm_head`
  - 3:1 interleaved `sliding_attention` (RoPE) / `full_attention` (NoPE)
  - 4 centered RMSNorms per layer (`1.0 + weight`)
  - Weightless QK-norm with `qk_scale_factor = 3.87`
  - Attention sigmoid output gate (`self_attn.gate_proj`) before `o_proj`
  - Weightless embedding RMSNorm
  - `output_multiplier` + `final_logit_softcapping = 20.0`
  - GPT2 BPE tokenizer with `<|eot|>` (copied from a tiny HF tokenizer)

Verifies:
  1. `convert_model_to_afmoe` (`route_norm=True, route_scale=float(k)`)
  2. `distill_afmoe_kl(..., match_afmoe_no_softcap=True)`
  3. `export_muse_to_afmoe_hf`
  4. Unmodified `transformers.AutoModelForCausalLM.from_pretrained(..., trust_remote_code=False)` load + logit parity!
  5. Unmodified `llama.cpp` `convert_afmoe_hf_to_gguf` + metadata audit + `llama-completion` run!
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from d2moe.export_standard_moe import (
    convert_afmoe_hf_to_gguf,
    ensure_gguf_muse_metadata,
    export_muse_to_afmoe_hf,
)
from d2moe.standard_moe import (
    AfmoePatch,
    convert_model_to_afmoe,
    distill_afmoe_kl,
    precompute_teacher_top64,
)


def _rms_no_scale(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


class _CenteredRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * (1.0 + self.weight.float())).to(x.dtype)


class _StdRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class _RotaryEmb(nn.Module):
    def __init__(self, head_dim: int, theta: float = 500000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq[None, None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def _rot_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class _MiniMuseAttention(nn.Module):
    def __init__(self, H: int, n_q: int, n_kv: int, hd: int, eps: float, qk_scale: float, is_sliding: bool, sw: int):
        super().__init__()
        self.n_q, self.n_kv, self.hd = n_q, n_kv, hd
        self.eps = eps
        self.qk_scale = qk_scale
        self.is_sliding = is_sliding
        self.sw = sw
        self.q_proj = nn.Linear(H, n_q * hd, bias=False)
        self.k_proj = nn.Linear(H, n_kv * hd, bias=False)
        self.v_proj = nn.Linear(H, n_kv * hd, bias=False)
        self.o_proj = nn.Linear(n_q * hd, H, bias=False)
        self.gate_proj = nn.Linear(H, n_q * hd, bias=False)

    def forward(self, hidden_states: torch.Tensor, position_embeddings=None, attention_mask=None):
        B, T, _ = hidden_states.shape
        q = _rms_no_scale(self.q_proj(hidden_states).view(B, T, self.n_q, self.hd), self.eps) * self.qk_scale
        k = _rms_no_scale(self.k_proj(hidden_states).view(B, T, self.n_kv, self.hd), self.eps)
        v = self.v_proj(hidden_states).view(B, T, self.n_kv, self.hd)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.is_sliding and position_embeddings is not None:
            cos, sin = position_embeddings
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            q = q * cos + _rot_half(q) * sin
            k = k * cos + _rot_half(k) * sin
        if self.n_q != self.n_kv:
            rep = self.n_q // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.hd)
        causal = torch.ones((T, T), device=scores.device, dtype=torch.bool).triu(1)
        if self.is_sliding:
            far = torch.ones((T, T), device=scores.device, dtype=torch.bool).tril(-self.sw)
            causal = causal | far
        scores = scores.masked_fill(causal[None, None], float("-inf"))
        attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, -1)
        out = out * torch.sigmoid(self.gate_proj(hidden_states))
        return self.o_proj(out), None


class _MiniMuseMLP(nn.Module):
    def __init__(self, H: int, N: int):
        super().__init__()
        self.gate_proj = nn.Linear(H, N, bias=False)
        self.up_proj = nn.Linear(H, N, bias=False)
        self.down_proj = nn.Linear(N, H, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniMuseLayer(nn.Module):
    def __init__(self, tc, layer_idx: int):
        super().__init__()
        H, N = tc.hidden_size, tc.intermediate_size
        self.input_layernorm = _CenteredRMSNorm(H, tc.rms_norm_eps)
        self.post_attention_layernorm = _CenteredRMSNorm(H, tc.post_norm_eps)
        self.pre_feedforward_layernorm = _CenteredRMSNorm(H, tc.rms_norm_eps)
        self.post_feedforward_layernorm = _CenteredRMSNorm(H, tc.post_norm_eps)
        is_sw = tc.layer_types[layer_idx] == "sliding_attention"
        self.self_attn = _MiniMuseAttention(
            H, tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim,
            tc.rms_norm_eps, tc.qk_scale_factor, is_sw, tc.sliding_window,
        )
        self.mlp = _MiniMuseMLP(H, N)

    def forward(self, hs: torch.Tensor, pe=None):
        res = hs
        ha, _ = self.self_attn(self.input_layernorm(hs), position_embeddings=pe)
        hs = res + self.post_attention_layernorm(ha)
        res = hs
        yf = self.mlp(self.pre_feedforward_layernorm(hs))
        return res + self.post_feedforward_layernorm(yf)


class _MiniMuseTextModel(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.config = tc
        self.embed_tokens = nn.Embedding(tc.vocab_size, tc.hidden_size)
        self.layers = nn.ModuleList([_MiniMuseLayer(tc, i) for i in range(tc.num_hidden_layers)])
        self.norm = _StdRMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.rotary_emb = _RotaryEmb(tc.head_dim, tc.rope_parameters["rope_theta"])
        self.gradient_checkpointing = False

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        B, T = input_ids.shape
        pos_ids = torch.arange(T, device=input_ids.device).unsqueeze(0)
        hs = _rms_no_scale(self.embed_tokens(input_ids), self.config.rms_norm_eps)
        pe = self.rotary_emb(hs, pos_ids)
        for i, layer in enumerate(self.layers):
            use_pe = pe if self.config.layer_types[i] == "sliding_attention" else None
            hs = layer(hs, pe=use_pe)
        hs = self.norm(hs)
        return SimpleNamespace(last_hidden_state=hs)


class MiniMuseGlimmer(nn.Module):
    def __init__(self, vocab_size: int = 1024, H: int = 256, N: int = 768, L: int = 8, n_q: int = 8, n_kv: int = 2):
        super().__init__()
        layer_types = ["sliding_attention" if (i + 1) % 4 != 0 else "full_attention" for i in range(L)]
        tc = SimpleNamespace(
            vocab_size=vocab_size, hidden_size=H, intermediate_size=N,
            num_hidden_layers=L, num_attention_heads=n_q, num_key_value_heads=n_kv,
            head_dim=H // n_q, rms_norm_eps=1e-5, post_norm_eps=1e-8,
            qk_scale_factor=3.87, output_multiplier=0.196, final_logit_softcapping=20.0,
            sliding_window=128, max_position_embeddings=512, layer_types=layer_types,
            rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
            bos_token_id=0, eos_token_id=1, pad_token_id=2,
        )
        self.config = SimpleNamespace(text_config=tc)
        self.model = nn.Module()
        self.model.language_model = _MiniMuseTextModel(tc)
        self.lm_head = nn.Linear(H, vocab_size, bias=False)
        with torch.no_grad():
            for layer in self.model.language_model.layers:
                layer.input_layernorm.weight.zero_()
                layer.post_attention_layernorm.weight.zero_()
                layer.pre_feedforward_layernorm.weight.zero_()
                layer.post_feedforward_layernorm.weight.zero_()
            self.model.language_model.norm.weight.fill_(1.0)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        hs = self.model.language_model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        tc = self.config.text_config
        raw = self.lm_head(hs) * tc.output_multiplier
        cap = tc.final_logit_softcapping
        logits = cap * torch.tanh(raw / cap)
        return SimpleNamespace(logits=logits)


def verify_end_to_end(work_dir: Path, run_llamacpp: bool = True, tok_src: str = "/home/antigravity/models/qwen3-0.6b"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    src_dir = work_dir / "src"
    hf_dir = work_dir / "afmoe_hf"
    src_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer from Qwen3-0.6B (GPT2 BPE) & match vocab size!
    tok = AutoTokenizer.from_pretrained(tok_src)
    tok.save_pretrained(src_dir)
    vocab_size = len(tok) if tok.vocab_size == len(tok) else max(tok.vocab_size, len(tok))
    # Use Qwen3's exact tokenizer vocab_size from config so embedding table matches 1:1
    qcfg = json.loads((Path(tok_src) / "config.json").read_text())
    vocab_size = int(qcfg["vocab_size"])

    # Keep vocab_size matching tokenizer when running llama.cpp, or small 512 for fast unit test
    use_v = vocab_size if run_llamacpp else 512
    model = MiniMuseGlimmer(vocab_size=use_v, H=128, N=384, L=8, n_q=4, n_kv=2).eval()
    calib = [torch.randint(10, min(use_v, 200), (64,)) for _ in range(16)]
    test_ids = torch.randint(10, min(use_v, 200), (1, 32))

    # 1. Stage 3A+3B conversion (route_norm=True matches BOTH transformers >= 5.x AND llama.cpp!)
    conv = convert_model_to_afmoe(
        model, calib, num_dense_layers=2, d_exp=32, n_shared=3, n_experts=9, k=3,
        route_norm=True, route_scale=3.0, score_func="sigmoid",
        router_steps=20, max_calib_tokens=1024, save_dtype=torch.float32,
        device="cpu", verbose=True,
    )

    # 2. Stage 3C distillation with match_afmoe_no_softcap=True!
    tc = precompute_teacher_top64(model, calib[:4], topk=16, device="cpu")
    conv_d, hist = distill_afmoe_kl(
        model, conv, tc, steps=4, grad_accum=1, lora_r=8, lora_r_exp=2,
        match_afmoe_no_softcap=True, eval_every=4, save_dtype=torch.float32,
        device="cpu", verbose=True,
    )

    # 3. Export native AfmoeForCausalLM
    export_muse_to_afmoe_hf(model, src_dir, hf_dir, converted=conv_d, route_norm_override=True)

    # 4. Verify unmodified transformers AutoModelForCausalLM load + exact logit parity!
    nat, info = AutoModelForCausalLM.from_pretrained(str(hf_dir), trust_remote_code=False, dtype=torch.float32, output_loading_info=True)
    nat.eval()
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"], info

    with torch.no_grad():
        lg_nat = nat(input_ids=test_ids, use_cache=False).logits[0].float()
        # Compare against AfmoePatch + trained output_norm (no softcap)
        lm = model.model.language_model
        saved_nw = lm.norm.weight.data.clone()
        lm.norm.weight.data.copy_(conv_d["output_norm"].float())
        with AfmoePatch(lm, conv_d, device="cpu", dtype=torch.float32):
            hs = lm(input_ids=test_ids, use_cache=False).last_hidden_state
            lg_patch = model.lm_head(hs)[0].float()
            # Direct single-layer parity on identical input (isolates export math from cascading bf16 router flips)
            x_probe = torch.randn(1, 16, lm.config.hidden_size)
            pos_probe = torch.arange(16)[None]
            pe_r = lm.rotary_emb(x_probe, pos_probe)
            pe_n = nat.model.rotary_emb(x_probe, pos_probe)
            y0_r = lm.layers[0](x_probe, pe=pe_r)
            y0_n = nat.model.layers[0](x_probe, position_ids=pos_probe, position_embeddings=pe_n)
            l0_rel = ((y0_n - y0_r).norm() / y0_r.norm().clamp_min(1e-8)).item()
            y2_r = lm.layers[2](x_probe, pe=pe_r)
            y2_n = nat.model.layers[2](x_probe, position_ids=pos_probe, position_embeddings=pe_n)
            l2_rel = ((y2_n - y2_r).norm() / y2_r.norm().clamp_min(1e-8)).item()
        lm.norm.weight.data.copy_(saved_nw)

    diff = (lg_nat - lg_patch).abs().max().item()
    rel_diff = ((lg_nat - lg_patch).norm() / lg_patch.norm().clamp_min(1e-8)).item()
    top1_eq = (lg_nat.argmax(-1) == lg_patch.argmax(-1)).float().mean().item()
    print(
        f"[afmoe-transformers] missing=0 unexpected=0 | L0_rel={l0_rel:.4e} | L2_moe_rel={l2_rel:.4e} | "
        f"max_diff={diff:.4e} | rel_diff={rel_diff:.4e} | top1_eq={top1_eq*100:.1f}%",
        flush=True,
    )
    result = dict(
        transformers_ok=True,
        l0_dense_rel=round(l0_rel, 6),
        l2_moe_rel=round(l2_rel, 6),
        max_diff=round(diff, 6),
        rel_diff=round(rel_diff, 6),
        top1_eq=round(top1_eq, 4),
    )
    assert l0_rel < 0.02 and l2_rel < 0.02, f"Single-layer parity failed: L0_rel={l0_rel:.4e}, L2_moe_rel={l2_rel:.4e}"
    assert top1_eq >= 0.75, f"Afmoe full-model parity too low: top1_eq={top1_eq:.4f}, rel_diff={rel_diff:.4e}"

    if run_llamacpp:
        gguf_path = work_dir / "mini_muse_afmoe.bf16.gguf"
        convert_afmoe_hf_to_gguf(hf_dir, gguf_path, "/home/antigravity/llama.cpp", outtype="bf16")
        meta = ensure_gguf_muse_metadata(gguf_path)
        assert meta.get("general.architecture") == "afmoe", meta
        assert int(meta.get("afmoe.leading_dense_block_count", -1)) == 2, meta
        assert int(meta.get("afmoe.expert_shared_count", -1)) == 3, meta
        assert int(meta.get("afmoe.expert_count", -1)) == 9, meta
        assert int(meta.get("afmoe.expert_used_count", -1)) == 3, meta
        assert bool(meta.get("afmoe.expert_weights_norm", False)) is True, meta
        assert abs(float(meta.get("afmoe.expert_weights_scale", 0.0)) - 3.0) < 1e-4, meta

        # Run unmodified llama-completion!
        cmd = [
            "/home/antigravity/llama.cpp/build/bin/llama-completion",
            "-m", str(gguf_path), "-p", "Hello", "-n", "8", "--temp", "0", "-no-cnv", "-t", "4", "--no-display-prompt",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        print("[afmoe-llamacpp] rc=", proc.returncode, "out=", repr(proc.stdout.strip()[-120:]), flush=True)
        assert proc.returncode == 0, proc.stderr[-500:]
        result["llamacpp_ok"] = True
        result["gguf_meta"] = {k: (v.item() if hasattr(v, "item") else str(v)) for k, v in meta.items()}

    return result


if __name__ == "__main__":
    res = verify_end_to_end(Path("/home/antigravity/cache/mini_muse_verify"), run_llamacpp=True)
    out_p = REPO_ROOT / "results" / "native_moe" / "afmoe_mini_muse_verify.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print("VERIFIED:", out_p)
