"""Runs in the sandbox (/marimo/moe). Usage: swe_gen.py dense|experts|neurons  -> outputs_<mode>.json"""
import json, os, sys, time, torch
from common import *
import moe
from transformers import AutoModelForImageTextToText, AutoTokenizer

mode = sys.argv[1]
tasks = json.load(open(f"{ROOT}/tasks.json"))
model = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16, device_map="cpu",
                                                    attn_implementation="sdpa")
lm = model.model.language_model
lm._lm_head = model.lm_head
apply_lora(lm)
del lm._lm_head
model.to(DEV).eval().requires_grad_(False)
tok = AutoTokenizer.from_pretrained(f"{ROOT}/base")
tok.padding_side = "left"

if mode != "dense":
    routers = [{k: v.cuda() for k, v in r.items()} for r in torch.load(f"{ROOT}/routers3.pt")]
    for r, U in zip(routers, torch.load(f"{ROOT}/outbasis3.pt")):
        r["U"] = U.cuda()
    target = 3.0 if mode == "experts" else 0.6
    eps = next(a["eps"] for a in json.load(open(f"{ROOT}/alloc3_{mode}.json")) if a["target"] == target)
    kw = (dict(mode="experts", router="sketch", rank=1024, unc=0.3, tail=1024, k=4) if mode == "experts"
          else dict(mode="neurons", router="gate", rank=1024, unc=0.5, frac=1.0))
    moe.Patch(lm, routers, eps=eps, **kw).__enter__()


def chunked(f):
    """Long prompts: run the FFN 4096 tokens at a time (the router alone needs 160 kB per token)."""
    def fwd(x):
        flat = x.reshape(-1, 1, x.shape[-1])
        return f(x) if len(flat) <= 4096 else torch.cat([f(c) for c in flat.split(4096)]).reshape(x.shape)
    return fwd


for layer in lm.layers:
    layer.mlp.forward = chunked(layer.mlp.forward)

FORMAT = """Solve the issue by editing the files above. Your final answer must consist of one or more edit blocks:

<<<<<<< SEARCH path/to/file.py
exact lines copied from that file, without the line numbers
=======
the replacement lines
>>>>>>> REPLACE

Copy the SEARCH lines exactly, including indentation, and keep each block small."""


def prompt(t):
    text = t["text"].split("</code>")[0] + "</code>\n" + FORMAT
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                   tokenize=False, reasoning_effort="medium")


out_path = f"{ROOT}/outputs_{mode}.json"
done = json.load(open(out_path)) if os.path.exists(out_path) else {}
todo = sorted(((len(tok(prompt(t), add_special_tokens=False).input_ids), t) for t in tasks
               if t["instance_id"] not in done), key=lambda x: x[0])     # short first: most tasks done early
batches = []
for n, t in todo:
    if batches and len(batches[-1]) < 8 and (len(batches[-1]) + 1) * n <= 100_000:
        batches[-1].append(t)
    else:
        batches.append([t])


def generate(batch):
    enc = tok([prompt(t) for t in batch], add_special_tokens=False, return_tensors="pt", padding=True).to(DEV)
    try:
        out = model.generate(**enc, max_new_tokens=4000, do_sample=False, eos_token_id=[200001, 200008],
                             pad_token_id=200018)
    except torch.OutOfMemoryError:
        if len(batch) == 1:
            raise
        torch.cuda.empty_cache()
        return generate(batch[: len(batch) // 2]) + generate(batch[len(batch) // 2:])
    return [o[o != 200018] for o in out[:, enc.input_ids.shape[1]:].cpu()]


for i, batch in enumerate(batches):
    t0 = time.time()
    for t, o in zip(batch, generate(batch)):
        done[t["instance_id"]] = {"text": tok.decode(o), "tokens": len(o)}
    json.dump(done, open(out_path, "w"))
    print(f"{mode} batch {i + 1}/{len(batches)}: {len(done)}/{len(tasks)} done, "
          f"{max(done[t['instance_id']]['tokens'] for t in batch)} tokens, {time.time() - t0:.0f} s", flush=True)
print("SWE_DONE", mode, flush=True)
