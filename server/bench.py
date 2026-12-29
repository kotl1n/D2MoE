"""Quick benchmark: MMLU (10 per subject), GSM8K (40), speed. Usage: bench.py dense|moe"""
import json, os, random, re, sys, time, collections, torch
from common import *
import sketchroute as sr

kind = sys.argv[1]
if kind == "dense":
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    model = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16, device_map="cpu",
                                                        attn_implementation="sdpa")
    lm = model.model.language_model
    lm._lm_head = model.lm_head
    apply_lora(lm)
    del lm._lm_head
    model.to(DEV).eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(f"{ROOT}/base")
    presets = ["dense"]
else:
    model, tok = sr.load(f"{ROOT}/muse-glimmer-sketchroute")
    presets = ["exact", "experts-adaptive3.0", "experts-top3", "experts-adaptive2.0", "experts-top2",
               "neurons60", "neurons50"]

from datasets import load_dataset
mm = load_dataset("cais/mmlu", "all", split="test")
rng = random.Random(0)
by = collections.defaultdict(list)
for i, s in enumerate(mm["subject"]):
    by[s].append(i)
mmlu = [mm[i] for s in sorted(by) for i in rng.sample(by[s], 10)]
gsm = load_dataset("openai/gsm8k", "main", split="test")
gsm = [gsm[i] for i in rng.sample(range(len(gsm)), 40)]
letters = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]


def chat(text):
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                   tokenize=False, reasoning_effort="low")


def ids(text):
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)


@torch.no_grad()
def run_mmlu():
    hit = 0
    preds = []
    for q in mmlu:
        body = "\n".join(f"{c}. {t}" for c, t in zip("ABCD", q["choices"]))
        p = chat(f"The following is a multiple choice question about {q['subject'].replace('_', ' ')}.\n\n"
                 f"{q['question']}\n\n{body}\n\nAnswer with the letter only.") + " to=user<|message|>"
        z = model(input_ids=ids(p), use_cache=False, logits_to_keep=1).logits[0, -1]
        preds.append(int(z[letters].argmax()))
        hit += preds[-1] == q["answer"]
    return hit / len(mmlu), preds


def run_gsm(batch=20):
    tok.padding_side = "left"
    hit, lengths, texts = 0, [], []
    for i in range(0, len(gsm), batch):
        rows = gsm[i:i + batch]
        enc = tok([chat(r["question"] + "\nEnd your reply with 'Answer: <number>'.") for r in rows],
                  add_special_tokens=False, return_tensors="pt", padding=True).to(DEV)
        out = model.generate(**enc, max_new_tokens=700, do_sample=False, pad_token_id=200018)
        for r, o in zip(rows, out[:, enc.input_ids.shape[1]:]):
            o = o[o != 200018]
            lengths.append(len(o))
            text = tok.decode(o).split("to=user<|message|>")[-1].replace(",", "")
            found = re.findall(r"Answer:\D{0,8}?(-?\d+(?:\.\d+)?)", text) or re.findall(r"-?\d+(?:\.\d+)?", text)
            gold = float(r["answer"].split("####")[1].strip().replace(",", ""))
            hit += bool(found) and float(found[-1]) == gold
            texts.append(text[-300:])
    return hit / len(gsm), sum(lengths) / len(lengths), texts


@torch.no_grad()
def run_speed():
    x = build_data(tok)["test"]["en"][:4].to(DEV)
    one = ids(chat("Write a long story about a lighthouse keeper."))
    for m in (sr.mlps(model) if kind == "moe" else []):
        m.count = False
    model(input_ids=x[:1], use_cache=False, logits_to_keep=1)
    torch.cuda.synchronize(); t = time.time()
    for row in x:
        model(input_ids=row[None], use_cache=False, logits_to_keep=1)
    torch.cuda.synchronize(); pre = x.numel() / (time.time() - t)
    model.generate(one, max_new_tokens=8, do_sample=False, pad_token_id=200018)
    torch.cuda.synchronize(); t = time.time()
    model.generate(one, max_new_tokens=96, min_new_tokens=96, do_sample=False, pad_token_id=200018)
    torch.cuda.synchronize(); gen = 96 / (time.time() - t)
    for m in (sr.mlps(model) if kind == "moe" else []):
        m.count = True
    return pre, gen


for name in presets:
    if kind == "moe":
        sr.set_routing(model, preset=name)
    t = time.time()
    path = f"{ROOT}/bench_{name}.json"
    old = json.load(open(path)) if os.path.exists(path) else None
    if old:                                   # MMLU is a single forward pass: unaffected by the stop-token bug
        acc, preds, pre, gen = old["mmlu"], old["preds"], old["prefill"], old["gen"]
    else:
        acc, preds = run_mmlu()
        pre, gen = run_speed()
    print(name, "mmlu", round(acc, 4), round(time.time() - t), "s", flush=True)
    print(name, "speed prefill", round(pre), "gen", round(gen, 1), flush=True)
    t = time.time()
    g, ln, texts = run_gsm()
    print(name, "gsm8k", g, "avg_len", round(ln), round(time.time() - t), "s", flush=True)
    json.dump(dict(preset=name, mmlu=acc, preds=preds, gsm8k=g, gsm_len=ln, texts=texts, prefill=pre, gen=gen),
              open(f"{ROOT}/bench_{name}.json", "w"))
print("ALLDONE", flush=True)
