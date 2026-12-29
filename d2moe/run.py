"""Use a converted model: generate text, or measure how far the sparse model is from the dense one.

    python -m d2moe.run MODEL_DIR model.d2moe.pt --active 0.65 --prompt "Why is the sky blue?"
    python -m d2moe.run MODEL_DIR model.d2moe.pt --active 0.65 --eval heldout.txt
"""
import argparse

import torch

from .convert import kl, load_model, log_probs, patch, token_chunks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("artifact", help="file written by d2moe.convert")
    ap.add_argument("--active", type=float, default=0.65, help="share of FFN neurons computed per token")
    ap.add_argument("--rank", type=int, help="router rank (default: the rank of the artifact)")
    ap.add_argument("--cascade", type=float, help="extra share of candidates re-scored with the exact gate "
                    "(default 0.25 for upfirst, else 0.1)")
    ap.add_argument("--router", choices=["sketch", "mixture", "upfirst"], help="default: upfirst")
    ap.add_argument("--fill", choices=["int2", "int4", "tail", "none"], help="skipped neurons (default int2 for "
                    "upfirst: a 2-bit copy of down)")
    ap.add_argument("--beta", type=float, help="weight of the mean offset in the neuron score")
    ap.add_argument("--prompt")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--eval", nargs="+", help="text files for KL and top-1 agreement with the dense model")
    ap.add_argument("--chunks", type=int, default=8)
    args = ap.parse_args()
    model, tok = load_model(args.model)
    art = torch.load(args.artifact, map_location="cpu", weights_only=False)
    sparse = patch(model, art, active=args.active, rank=args.rank, cascade=args.cascade, router=args.router,
                   beta=args.beta, fill=args.fill)
    if args.eval:
        rows = token_chunks(tok, args.eval, args.chunks)
        reference = log_probs(model, rows)
        with sparse:
            score, same = kl(model, rows, reference)
        print(f"KL {score:.4f}  top-1 agreement {same:.3f}  neurons computed {sum(sparse.used) / len(sparse.used):.3f}")
    if args.prompt:
        text = tok.apply_chat_template([{"role": "user", "content": args.prompt}], add_generation_prompt=True,
                                       tokenize=False) if tok.chat_template else args.prompt
        enc = tok(text, add_special_tokens=False, return_tensors="pt").to(next(model.parameters()).device)
        for name, context in (("dense", None), ("sparse", sparse)):
            if context:
                context.__enter__()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
            if context:
                context.__exit__(None, None, None)
            print(f"--- {name}\n" + tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
