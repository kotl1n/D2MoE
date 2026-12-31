"""GPU experiment & distillation driver for Muse-Glimmer-1.5-30B -> native zero-fork AfmoeForCausalLM."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path("/marimo/D2MoE") if Path("/marimo/D2MoE").exists() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from d2moe.export_standard_moe import export_muse_to_afmoe_hf
from d2moe.standard_moe import (
    AfmoePatch,
    _get_decoder,
    _get_text_config,
    _has_muse_softcap,
    convert_model_to_afmoe,
    distill_afmoe_kl,
    precompute_teacher_top64,
)


def _interleave(*lists):
    out = []
    for i in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if i < len(x):
                out.append(x[i])
    return out


def _stream_texts(name: str, cfg: str | None, split: str, col, min_len: int, limit: int) -> list[str]:
    from datasets import load_dataset
    ds = load_dataset(name, cfg, split=split, streaming=True) if cfg else load_dataset(name, split=split, streaming=True)
    out = []
    for row in ds:
        if isinstance(col, tuple):
            txt = "\n".join(str(row.get(c, "") or "").strip() for c in col).strip()
        else:
            txt = str(row.get(col, "") or "").strip()
        if len(txt) >= min_len:
            out.append(txt)
            if len(out) >= limit:
                break
    return out


def _pack(tok, texts: list[str], seq_len: int, n_chunks: int, bos: int) -> list[torch.Tensor]:
    ids: list[int] = []
    for t in texts:
        ids.extend(tok(t, add_special_tokens=False).input_ids + [bos])
        if len(ids) >= seq_len * (n_chunks + 2):
            break
    chunks = []
    for s in range(0, len(ids) - seq_len, seq_len):
        chunks.append(torch.tensor([bos] + ids[s : s + seq_len - 1], dtype=torch.long))
        if len(chunks) >= n_chunks:
            break
    return chunks


def build_or_load_corpus(model_dir: str, out_path: Path, seq_len: int = 512):
    if out_path.exists():
        return torch.load(out_path, weights_only=False)
    from transformers import AutoTokenizer
    print(f"[corpus] Building {out_path} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    bos = tok.bos_token_id if tok.bos_token_id is not None else (tok.eos_token_id or 0)

    en_tr = _stream_texts("Salesforce/wikitext", "wikitext-2-raw-v1", "train", "text", 300, 800)
    en_te = _stream_texts("Salesforce/wikitext", "wikitext-2-raw-v1", "test", "text", 300, 200)
    ru_all = _stream_texts("wikimedia/wikipedia", "20231101.ru", "train", "text", 300, 400)
    code_all = _stream_texts("Vezora/Tested-143k-Python-Alpaca", None, "train", ("instruction", "output"), 250, 600)
    math_tr = _stream_texts("openai/gsm8k", "main", "train", ("question", "answer"), 150, 600)
    math_te = _stream_texts("openai/gsm8k", "main", "test", ("question", "answer"), 150, 200)

    calib = _interleave(
        _pack(tok, en_tr[:500], seq_len, 24, bos),
        _pack(tok, ru_all[:250], seq_len, 16, bos),
        _pack(tok, code_all[:400], seq_len, 24, bos),
        _pack(tok, math_tr[:400], seq_len, 16, bos),
    )
    test = {
        "en": _pack(tok, en_te[:150], seq_len, 3, bos),
        "ru": _pack(tok, ru_all[280:400], seq_len, 3, bos),
        "code": _pack(tok, code_all[450:600], seq_len, 3, bos),
        "math": _pack(tok, math_te[:150], seq_len, 3, bos),
    }
    data = dict(calib=calib, test=test, seq_len=seq_len)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, out_path)
    print(f"[corpus] Saved calib={len(calib)}x{seq_len} test={{k:len(v) for k,v in test.items()}}", flush=True)
    return data


def load_muse_gpu(model_dir: str):
    from transformers import AutoModelForImageTextToText
    t0 = time.time()
    m = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cpu", attn_implementation="sdpa"
    )
    m.model.language_model.to("cuda")
    m.lm_head.to("cuda")
    for nm in (
        "visual", "vision_tower", "vision_model", "vision_adapter", "vision_projection",
        "multi_modal_projector", "mm_projector", "perception_emb_norm",
    ):
        if getattr(m.model, nm, None) is not None:
            setattr(m.model, nm, None)
    m.eval().requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[load] Muse loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    return m


@torch.no_grad()
def forward_muse_logits(model, ids: torch.Tensor, no_softcap: bool = False, output_norm_w: torch.Tensor | None = None) -> torch.Tensor:
    lm = _get_decoder(model)
    tc = _get_text_config(model)
    if no_softcap:
        saved_w = lm.norm.weight.data.clone()
        try:
            if output_norm_w is not None:
                lm.norm.weight.data.copy_(output_norm_w.to(lm.norm.weight.device, dtype=lm.norm.weight.dtype))
            else:
                out_mult = float(getattr(tc, "output_multiplier", 1.0))
                lm.norm.weight.data.copy_((lm.norm.weight.data.float() * out_mult * 0.55).to(lm.norm.weight.dtype))
            hs = lm(input_ids=ids, use_cache=False).last_hidden_state
            return model.lm_head(hs)[0, :-1].float()
        finally:
            lm.norm.weight.data.copy_(saved_w)
    hs = lm(input_ids=ids, use_cache=False).last_hidden_state
    raw = model.lm_head(hs) * float(getattr(tc, "output_multiplier", 1.0))
    cap = float(getattr(tc, "final_logit_softcapping", 20.0))
    return (cap * torch.tanh(raw / cap))[0, :-1].float()


@torch.no_grad()
def compute_or_load_ref(model, test_dict, ref_path: Path):
    if ref_path.exists():
        return torch.load(ref_path, weights_only=False)
    print(f"[ref] Computing dense BF16 reference -> {ref_path}", flush=True)
    # Keep top-64 teacher logprobs + tail mass per token (tiny memory, exact tail-bucketed KL)
    # plus exact full-vocab top1 + dense PPL
    ref = {"topk": {}, "tail_p": {}, "top1": {}, "ppl": 0.0, "nll_by": {}}
    tot_nll = tot_tok = 0.0
    for dom, rows in test_dict.items():
        tk_list, tp_list, t1_list = [], [], []
        d_nll = d_tok = 0.0
        for r in rows:
            lg = forward_muse_logits(model, r[None].to("cuda"), no_softcap=False)
            lp = F.log_softmax(lg, dim=-1)
            tgt = r[1:].to("cuda")
            nll = F.nll_loss(lp, tgt, reduction="sum").item()
            topv, topi = lp.topk(128, dim=-1)
            tail = (1.0 - topv.exp().sum(-1)).clamp_min(1e-7)
            tk_list.append((topi.to(torch.int32).cpu(), topv.to(torch.float16).cpu()))
            tp_list.append(tail.to(torch.float16).cpu())
            t1_list.append(topi[:, 0].to(torch.int32).cpu())
            d_nll += nll
            d_tok += r.shape[0] - 1
        ref["topk"][dom] = tk_list
        ref["tail_p"][dom] = tp_list
        ref["top1"][dom] = t1_list
        ref["nll_by"][dom] = d_nll / max(1, d_tok)
        tot_nll += d_nll
        tot_tok += d_tok
    ref["ppl"] = math.exp(tot_nll / max(1, tot_tok))
    torch.save(ref, ref_path)
    print(f"[ref] Dense BF16 PPL = {ref['ppl']:.4f}", flush=True)
    return ref


@torch.no_grad()
def eval_vs_ref(model, test_dict, ref, no_softcap: bool = False, output_norm_w: torch.Tensor | None = None) -> dict:
    tot_kl = tot_same = tot_nll = tot_tok = 0.0
    kl_by = {}
    for dom, rows in test_dict.items():
        d_kl = d_tok = 0.0
        for r, (topi_c, topv_c), tail_c, t1_c in zip(rows, ref["topk"][dom], ref["tail_p"][dom], ref["top1"][dom]):
            lg = forward_muse_logits(model, r[None].to("cuda"), no_softcap=no_softcap, output_norm_w=output_norm_w)
            s_lp = F.log_softmax(lg, dim=-1)
            tgt = r[1:].to("cuda")
            nll = F.nll_loss(s_lp, tgt, reduction="sum").item()
            t_idx = topi_c.long().to("cuda")
            t_lp = topv_c.float().to("cuda")
            t_p = t_lp.exp()
            tail_p = tail_c.float().to("cuda").clamp_min(1e-7)
            s_top_lp = s_lp.gather(-1, t_idx)
            tail_q = (1.0 - s_top_lp.exp().sum(-1)).clamp_min(1e-7)
            kl = (t_p * (t_lp - s_top_lp)).sum(-1) + tail_p * (tail_p.log() - tail_q.log())
            d_kl += kl.clamp_min(0.0).sum().item()
            same = (s_lp.argmax(-1) == t1_c.long().to("cuda")).sum().item()
            n = r.shape[0] - 1
            d_tok += n
            tot_kl += kl.clamp_min(0.0).sum().item()
            tot_same += same
            tot_nll += nll
            tot_tok += n
        kl_by[f"kl_{dom}"] = round(d_kl / max(1, d_tok), 5)
    ppl = math.exp(tot_nll / max(1, tot_tok))
    return dict(
        kl=round(tot_kl / max(1, tot_tok), 5),
        top1=round(tot_same / max(1, tot_tok), 4),
        ppl=round(ppl, 4),
        dense_ppl=round(ref["ppl"], 4),
        ppl_ratio=round(ppl / max(ref["ppl"], 1e-6), 4),
        **kl_by,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/marimo/moe/base")
    ap.add_argument("--corpus", default="/marimo/moe/muse_corpus_L512.pt")
    ap.add_argument("--ref", default="/marimo/moe/muse_ref_L512.pt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--dense-layers", type=int, default=4)
    ap.add_argument("--d-exp", type=int, default=128)
    ap.add_argument("--n-shared", type=int, default=38)
    ap.add_argument("--n-experts", type=int, default=118)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--route-scale", type=float, default=None)
    ap.add_argument("--route-norm", action="store_true", default=True)
    ap.add_argument("--no-route-norm", dest="route_norm", action="store_false")
    ap.add_argument("--core-mode", default="dense_core")
    ap.add_argument("--cluster-mode", default="abs")
    ap.add_argument("--em-iters", type=int, default=2)
    ap.add_argument("--target-mode", default="matched")
    ap.add_argument("--router-init", default="bce")
    ap.add_argument("--router-steps", type=int, default=120)
    ap.add_argument("--sel-loss-w", type=float, default=0.2)
    ap.add_argument("--ste-alpha", type=float, default=0.15)
    ap.add_argument("--refit-mode", default="block_all")
    ap.add_argument("--block-iters", type=int, default=2)
    ap.add_argument("--calib-tokens", type=int, default=16384)
    ap.add_argument("--sequential", action="store_true")
    ap.add_argument("--load-conv", default="")
    ap.add_argument("--save-conv", default="")
    ap.add_argument("--distill-steps", type=int, default=0)
    ap.add_argument("--distill-seqs", type=int, default=48)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-r-exp", type=int, default=4)
    ap.add_argument("--lr-router", type=float, default=3e-4)
    ap.add_argument("--lr-lora", type=float, default=1.5e-4)
    ap.add_argument("--lr-norm", type=float, default=5e-4)
    ap.add_argument("--lr-scale", type=float, default=5e-4)
    ap.add_argument("--export-hf", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    corpus = build_or_load_corpus(args.model_dir, Path(args.corpus), seq_len=512)
    model = load_muse_gpu(args.model_dir)
    ref = compute_or_load_ref(model, corpus["test"], Path(args.ref))
    lm = _get_decoder(model)
    tc = _get_text_config(model)
    out_mult = float(getattr(tc, "output_multiplier", 1.0))

    rs = args.route_scale if args.route_scale is not None else (float(args.k) if args.route_norm else 2.0)
    res = {"name": args.name, "args": vars(args)}

    if args.load_conv:
        print(f"[load-conv] {args.load_conv}", flush=True)
        conv = torch.load(args.load_conv, weights_only=False)
    else:
        conv = convert_model_to_afmoe(
            model, corpus["calib"],
            num_dense_layers=args.dense_layers,
            d_exp=args.d_exp, n_shared=args.n_shared, n_experts=args.n_experts, k=args.k,
            score_func="sigmoid", route_norm=args.route_norm, route_scale=rs,
            core_mode=args.core_mode, cluster_mode=args.cluster_mode, em_iters=args.em_iters,
            target_mode=args.target_mode, router_init=args.router_init,
            router_steps=args.router_steps, sel_loss_w=args.sel_loss_w, ste_alpha=args.ste_alpha,
            refit_mode=args.refit_mode, block_iters=args.block_iters,
            sequential=args.sequential,
            max_calib_tokens=args.calib_tokens,
            save_dtype=torch.bfloat16, device="cuda", verbose=True,
        )
        res["active_frac"] = round(conv["config"]["active_frac"], 4)
        res["avg_rel_mse_before"] = round(conv["avg_rel_mse_before"], 5)
        res["avg_rel_mse_after"] = round(conv["avg_rel_mse_after"], 5)
        res["convert_sec"] = round(time.time() - t0, 1)

        with AfmoePatch(lm, conv, device="cuda", dtype=torch.bfloat16):
            ev_sc = eval_vs_ref(model, corpus["test"], ref, no_softcap=False)
            out_n = conv.get("output_norm")
            if out_n is None:
                out_n = lm.norm.weight.detach().float() * out_mult * 0.55
            ev_ns = eval_vs_ref(model, corpus["test"], ref, no_softcap=True, output_norm_w=out_n)
        res["stage3ab_softcap"] = ev_sc
        res["stage3ab_afmoe_nosc"] = ev_ns
        print(f"[eval 3AB softcap] {ev_sc}", flush=True)
        print(f"[eval 3AB afmoe_nosc] {ev_ns}", flush=True)

    if args.save_conv and not args.distill_steps:
        torch.save(conv, args.save_conv)
        print(f"[saved] {args.save_conv}", flush=True)

    if args.distill_steps > 0:
        t1 = time.time()
        n_d = min(args.distill_seqs, len(corpus["calib"]))
        tcache = precompute_teacher_top64(model, corpus["calib"][:n_d], topk=64, device="cuda")
        conv, hist = distill_afmoe_kl(
            model, conv, tcache,
            steps=args.distill_steps, grad_accum=args.grad_accum,
            lr_router=args.lr_router, lr_lora=args.lr_lora,
            lr_norm=args.lr_norm, lr_scale=args.lr_scale,
            lora_r=args.lora_r, lora_r_exp=args.lora_r_exp,
            ste_alpha=args.ste_alpha, learn_neuron_scale=True,
            match_afmoe_no_softcap=True, eval_every=max(50, args.distill_steps // 4),
            save_dtype=torch.bfloat16, device="cuda", verbose=True,
        )
        res["distill_sec"] = round(time.time() - t1, 1)
        res["distill_hist_tail"] = hist[-5:]
        with AfmoePatch(lm, conv, device="cuda", dtype=torch.bfloat16):
            ev_d = eval_vs_ref(model, corpus["test"], ref, no_softcap=True, output_norm_w=conv.get("output_norm"))
        res["stage3c_afmoe_nosc"] = ev_d
        print(f"[eval 3C afmoe_nosc] {ev_d}", flush=True)
        if args.save_conv:
            torch.save(conv, args.save_conv)
            print(f"[saved] {args.save_conv}", flush=True)

    if args.export_hf:
        export_muse_to_afmoe_hf(model, args.model_dir, args.export_hf, converted=conv, route_norm_override=args.route_norm)

    res["total_sec"] = round(time.time() - t0, 1)
    out_p = Path(args.out_json) if args.out_json else (REPO_ROOT / "results" / "muse_native" / f"{args.name}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[DONE] {out_p} in {res['total_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
