"""SWE-bench generation with the Bayes-scored neuron router (cascade) and per-layer budgets.

    python swe_gen3.py bayes60 bayes45     -> outputs_bayes60.json, outputs_bayes45.json
Needs routers3.pt, outbasis3.pt, alloc_neurons_best.json (neurons_muse.py) and tasks.json.
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer

from common import *
from d2moe import blocks as B

t0 = time.time()
say = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)
modes = sys.argv[1:]
TARGETS = {"bayes60": "0.6", "bayes45": "0.45", "bayes35": "0.35"}
tasks = json.load(open(f"{ROOT}/tasks.json"))
model = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16, device_map="cpu",
                                                    attn_implementation="sdpa")
lm, head = model.model.language_model, model.lm_head
lm._lm_head = head
apply_lora(lm)
del lm._lm_head
model.to(DEV).eval().requires_grad_(False)
tok = AutoTokenizer.from_pretrained(f"{ROOT}/base")
tok.padding_side = "left"
data = build_data(tok)
L = len(lm.layers)
mlps = [l.mlp for l in lm.layers]
H, N = 6656, 19968

routers = torch.load(f"{ROOT}/routers3.pt")
bases = torch.load(f"{ROOT}/outbasis3.pt")
cross = [torch.zeros(N, dtype=torch.float64, device=DEV) for _ in range(L)]
absa = [torch.zeros(N, dtype=torch.float64, device=DEV) for _ in range(L)]
count = [0] * L


def hook(i):
    def f(mod, args, out):
        x = args[0].reshape(-1, H)
        g, u = mod.gate_proj(x).float(), mod.up_proj(x).float()
        cross[i] += (g * u).sum(0, dtype=torch.float64)
        absa[i] += (F.silu(g) * u).abs().sum(0, dtype=torch.float64)
        count[i] += len(x)
    return f


handles = [m.register_forward_hook(hook(i)) for i, m in enumerate(mlps)]
with torch.no_grad():
    for row in data["calib"][:64]:
        lm(input_ids=row[None].cuda(), use_cache=False)
for h in handles:
    h.remove()
layouts = []
for i in range(L):
    routers[i]["tc"] = (cross[i] / count[i]).float().cpu()
    imp = (absa[i] / count[i]).float().cpu() * routers[i]["dn"].float().cpu()
    layouts.append(B.make_layout(dict(m=routers[i]["m"], imp=imp), 1, 0.13, "cpu"))
del cross, absa
torch.cuda.empty_cache()
say("routers ready")

alloc = json.load(open(f"{ROOT}/alloc_neurons_best.json"))


def chunked(f):
    """Long prompts: run the FFN 2048 tokens at a time (the router needs memory per token)."""
    def fwd(x):
        flat = x.reshape(-1, 1, x.shape[-1])
        return f(x) if len(flat) <= 2048 else torch.cat([f(c) for c in flat.split(2048)]).reshape(x.shape)
    return fwd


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


for mode in modes:
    eps = alloc[TARGETS[mode]]
    patch = B.BlockPatch(mlps, layouts, routers, bases=bases, name="n1", router="sketch", rank=1024, comp="tail",
                         tail=1024, score="bayes", cascade=0.1, eps=eps)
    patch.__enter__()
    for layer in lm.layers:
        layer.mlp.forward = chunked(layer.mlp.forward)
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

    @torch.no_grad()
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
        t1 = time.time()
        for t, o in zip(batch, generate(batch)):
            done[t["instance_id"]] = {"text": tok.decode(o), "tokens": len(o)}
        json.dump(done, open(out_path, "w"))
        say(f"{mode} batch {i + 1}/{len(batches)}: {len(done)}/{len(tasks)} done, "
            f"{max(done[t['instance_id']]['tokens'] for t in batch)} tokens, {time.time() - t1:.0f} s")
    patch.__exit__()
    used = sum(patch.used) / max(1, len(patch.used))
    json.dump({"mode": mode, "used": used}, open(f"{ROOT}/used_{mode}.json", "w"))
    say("SWE_DONE", mode, "mean share of neurons", round(used, 3))
    torch.cuda.empty_cache()
