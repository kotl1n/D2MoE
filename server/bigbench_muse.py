"""Larger benchmark samples for the headline configurations (dense, ~65% and ~50% of neurons).

MMLU: 20 questions per subject (1140), ARC-Challenge: 600, GSM8K: 100. Each finished number is appended to
bigbench.jsonl at once. Needs routers3.pt, outbasis3.pt, alloc_neurons_best.json.
"""
import collections
import json
import random
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

from common import *
from d2moe import blocks as B
from evals import Benchmarks

t0 = time.time()
say = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)
model = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16, device_map="cpu",
                                                    attn_implementation="sdpa")
lm, head = model.model.language_model, model.lm_head
lm._lm_head = head
apply_lora(lm)
del lm._lm_head
model.to(DEV).eval().requires_grad_(False)
tok = AutoTokenizer.from_pretrained(f"{ROOT}/base")
data = build_data(tok)
L = len(lm.layers)
mlps = [l.mlp for l in lm.layers]
H, N = 6656, 19968


class Big(Benchmarks):
    def __init__(self, model, tok):
        super().__init__(model, tok)
        mm = load_dataset("cais/mmlu", "all", split="test")
        rng = random.Random(0)
        by = collections.defaultdict(list)
        for i, s in enumerate(mm["subject"]):
            by[s].append(i)
        self.mmlu = [mm[i] for s in sorted(by) for i in rng.sample(by[s], 20)]
        gsm = load_dataset("openai/gsm8k", "main", split="test")
        self.gsm = [gsm[i] for i in random.Random(1).sample(range(len(gsm)), 100)]
        arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        self.arc = [arc[i] for i in random.Random(3).sample(range(len(arc)), 600)]


bench = Big(model, tok)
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
alloc = json.load(open(f"{ROOT}/alloc_neurons_best.json"))
say("ready")


def run(name, eps=None):
    patch = None
    if eps is not None:
        patch = B.BlockPatch(mlps, layouts, routers, bases=bases, name="n1", router="sketch", rank=1024, comp="tail",
                             tail=1024, score="bayes", cascade=0.1, eps=eps)
        patch.__enter__()
    for metric, fn in (("arc", bench.run_arc), ("mmlu", bench.run_mmlu), ("gsm8k", bench.run_gsm)):
        value = fn()
        used = sum(patch.used) / len(patch.used) if patch else 1.0
        res = dict(config=name, metric=metric, value=value, used=used)
        with open(f"{ROOT}/bigbench.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        say(res)
    if patch:
        patch.__exit__()
    torch.cuda.empty_cache()


run("dense")
run("neurons-0.6", alloc["0.6"])
run("neurons-0.45", alloc["0.45"])
say("BIGBENCH_DONE")
