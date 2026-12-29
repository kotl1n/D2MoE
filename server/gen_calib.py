"""Chat-format calibration data: the dense model answers prompts that are not in any benchmark test split."""
import ast, glob, random, sysconfig, torch
from common import *
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

model = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16, device_map="cpu",
                                                    attn_implementation="sdpa")
lm = model.model.language_model
lm._lm_head = model.lm_head
apply_lora(lm)
del lm._lm_head
model.to(DEV).eval().requires_grad_(False)
tok = AutoTokenizer.from_pretrained(f"{ROOT}/base")
tok.padding_side = "left"
rng = random.Random(7)


def chat(text, effort="low"):
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                   tokenize=False, reasoning_effort=effort)


def mc(q):
    body = "\n".join(f"{c}) {t}" for c, t in zip("ABCD", q["choices"]))
    return f"Choose the correct option.\n\n{q['question']}\n{body}"


jobs = []  # (prompt, max_new_tokens)
gsm = load_dataset("openai/gsm8k", "main", split="train")
jobs += [(chat(gsm[i]["question"]), 384) for i in rng.sample(range(len(gsm)), 128)]
dev = load_dataset("cais/mmlu", "all", split="dev")
order = rng.sample(range(len(dev)), len(dev))
jobs += [(chat(mc(dev[i])), 384) for i in order[:96]]
# answering without reasoning first (different wording from the benchmark prompt)
jobs += [(chat(mc(dev[i]) + "\nReply with one letter.") + " to=user<|message|>", 8) for i in order[96:224]]

oa = load_dataset("OpenAssistant/oasst1", split="train")
roots = [(r["lang"], r["text"]) for r in oa if r["parent_id"] is None and r["lang"] in ("en", "ru")]
en = [t for l, t in roots if l == "en"]
ru = [t for l, t in roots if l == "ru"]
rng.shuffle(en)
rng.shuffle(ru)
jobs += [(chat(t), 384) for t in en[:128]]
jobs += [(chat(t, "medium"), 384) for t in en[128:176]]
jobs += [(chat(t) + " to=user<|message|>", 256) for t in en[176:240]]
jobs += [(chat(t), 384) for t in ru[:112]]

docs = []
for path in sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/*.py")):
    try:
        tree = ast.parse(open(path, errors="ignore").read())
    except SyntaxError:
        continue
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and 80 < len(ast.get_docstring(n) or "") < 600:
            docs.append(ast.get_docstring(n))
jobs += [(chat("Write a Python function that does the following:\n" + d), 384) for d in rng.sample(docs, 64)]
print("jobs", len(jobs), "en", len(en), "ru", len(ru), flush=True)

eos = [200001, 200008]
jobs.sort(key=lambda j: (j[1], len(j[0])))
seqs = []
for i in range(0, len(jobs), 32):
    batch = jobs[i:i + 32]
    enc = tok([p[:6000] for p, _ in batch], add_special_tokens=False, return_tensors="pt", padding=True).to(DEV)
    out = model.generate(**enc, max_new_tokens=max(m for _, m in batch), do_sample=False,
                         eos_token_id=eos, pad_token_id=200018)
    for o in out.cpu():
        o = o[o != 200018]
        seqs.append(o)
    print("generated", len(seqs), "tokens", sum(map(len, seqs)), flush=True)
torch.save(seqs, f"{ROOT}/chat_seqs.pt")
print(tok.decode(seqs[-1])[-600:])
print("GEN_DONE", flush=True)
