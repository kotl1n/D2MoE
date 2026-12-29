"""Before/after benchmark. Usage: bench2.py dense|v1|v2

MMLU (570), GSM8K (40), ARC-Challenge (300, held out from calibration), KL on raw wiki/code text.
Results already measured for dense/v1 in bench_*.json are reused.
"""
import collections, json, os, random, re, sys, time, torch
from common import *
import sketchroute as sr
from datasets import load_dataset

which = sys.argv[1]
PRESETS = ["experts-adaptive3.0", "experts-adaptive2.5", "experts-adaptive2.0", "experts-top3", "experts-top2",
           "neurons60", "neurons50"]
if which == "dense":
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    model = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16, device_map="cpu",
                                                        attn_implementation="sdpa")
    lm = model.model.language_model
    lm._lm_head = model.lm_head
    apply_lora(lm)
    del lm._lm_head
    model.to(DEV).eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(f"{ROOT}/base")
    PRESETS = ["dense"]
else:
    model, tok = sr.load(f"{ROOT}/muse-glimmer-sketchroute" + ("-v2" if which == "v2" else ""))

mm = load_dataset("cais/mmlu", "all", split="test")
rng = random.Random(0)
by = collections.defaultdict(list)
for i, s in enumerate(mm["subject"]):
    by[s].append(i)
mmlu = [mm[i] for s in sorted(by) for i in rng.sample(by[s], 10)]
gsm = load_dataset("openai/gsm8k", "main", split="test")
gsm = [gsm[i] for i in rng.sample(range(len(gsm)), 40)]
arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
arc = [arc[i] for i in random.Random(3).sample(range(len(arc)), 300)]
letters = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDE"]
if which != "dense":          # KL against the dense outputs on raw wiki/code text
    test = build_data(tok)["test"]
    ref = torch.load(f"{ROOT}/ref.pt")


def chat(text):
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                   tokenize=False, reasoning_effort="low")


def ids(text):
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)


@torch.no_grad()
def choice(subject, question, options):
    body = "\n".join(f"{c}. {t}" for c, t in zip("ABCDE", options))
    p = chat(f"The following is a multiple choice question about {subject}.\n\n"
             f"{question}\n\n{body}\n\nAnswer with the letter only.") + " to=user<|message|>"
    z = model(input_ids=ids(p), use_cache=False, logits_to_keep=1).logits[0, -1]
    return int(z[letters[: len(options)]].argmax())


def run_gsm(batch=20):
    tok.padding_side = "left"
    hit, lengths = 0, []
    for i in range(0, len(gsm), batch):
        rows = gsm[i:i + batch]
        enc = tok([chat(r["question"] + "\nEnd your reply with 'Answer: <number>'.") for r in rows],
                  add_special_tokens=False, return_tensors="pt", padding=True).to(DEV)
        out = model.generate(**enc, max_new_tokens=700, do_sample=False, eos_token_id=[200001, 200008],
                             pad_token_id=200018)
        for r, o in zip(rows, out[:, enc.input_ids.shape[1]:]):
            o = o[o != 200018]
            lengths.append(len(o))
            text = tok.decode(o).split("to=user<|message|>")[-1].replace(",", "")
            found = re.findall(r"Answer:\D{0,8}?(-?\d+(?:\.\d+)?)", text) or re.findall(r"-?\d+(?:\.\d+)?", text)
            gold = float(r["answer"].split("####")[1].strip().replace(",", ""))
            hit += bool(found) and float(found[-1]) == gold
    return hit / len(gsm), sum(lengths) / len(lengths)


for name in PRESETS:
    if which != "dense":
        sr.set_routing(model, preset=name)
        for m in sr.mlps(model):
            m.count = False
    t = time.time()
    path = f"{ROOT}/bench_{name}.json"
    old = json.load(open(path)) if which != "v2" and os.path.exists(path) else None
    res = {"preset": name, "which": which}
    arc_pred = [choice("science", q["question"], q["choices"]["text"]) for q in arc]
    res["arc"] = sum(p == q["choices"]["label"].index(q["answerKey"]) for p, q in zip(arc_pred, arc)) / len(arc)
    if old:
        res["mmlu"], res["gsm8k"] = old["mmlu"], old["gsm8k"]
    else:
        pred = [choice(q["subject"].replace("_", " "), q["question"], q["choices"]) for q in mmlu]
        res["mmlu"] = sum(p == q["answer"] for p, q in zip(pred, mmlu)) / len(mmlu)
        res["mmlu_A"] = pred.count(0) / len(pred)
        res["gsm8k"], res["gsm_len"] = run_gsm()
    if which != "dense":
        r = evaluate(model.model.language_model, model.lm_head, test, ref, nchunks=2)["avg"]
        res["raw_top1"], res["raw_kl"] = r["top1"], r["kl"]
    if which == "v2":            # the budget actually spent, measured on the raw test text
        sr.set_routing(model, preset=name)
        evaluate(model.model.language_model, model.lm_head, test, ref, nchunks=2)
        res["used"] = sum(m.stat[0] / m.stat[1] for m in sr.mlps(model) if m.stat[1]) / 52
    json.dump(res, open(f"{ROOT}/bench2_{which}_{name}.json", "w"))
    print("RESULT", which, name, {k: round(v, 4) for k, v in res.items() if isinstance(v, float)},
          round(time.time() - t), "s", flush=True)
print("BENCH_DONE", which, flush=True)
