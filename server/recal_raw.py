"""v3: same procedure as recal.py, raw wiki/code text only. Calibrate, allocate and benchmark in one process.

Benchmarks run on moe.Patch (same computation as the sparse runtime), so nothing has to be exported first.
Most informative results come first, each saved as soon as it exists.
"""
import collections, json, random, re, sys, time, torch
from common import *
import moe
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

t0 = time.time()
say = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)
torch.manual_seed(0)
BUILD_ONLY = "build" in sys.argv          # routers and budgets only, no benchmarks
model = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16, device_map="cpu",
                                                    attn_implementation="sdpa")
lm, head = model.model.language_model, model.lm_head
lm._lm_head = head
apply_lora(lm)
del lm._lm_head
model.to(DEV).eval().requires_grad_(False)
tok = AutoTokenizer.from_pretrained(f"{ROOT}/base")
data = build_data(tok)
calib = data["calib"]
L = len(lm.layers)

stats = moe.calibrate(lm, calib)
C = [torch.zeros(6656, 6656, device="cuda") for _ in range(L)]
S = [torch.zeros(6656, device="cuda", dtype=torch.float64) for _ in range(L)]
n = [0] * L


def hook(i):
    def f(mod, args, out):
        y = out.reshape(-1, 6656).float()
        C[i].addmm_(y.T, y)
        S[i] += y.sum(0, dtype=torch.float64)
        n[i] += len(y)
    return f


hs = [l.mlp.register_forward_hook(hook(i)) for i, l in enumerate(lm.layers)]
with torch.no_grad():
    for row in calib[:64]:
        lm(input_ids=row[None].cuda(), use_cache=False)
for h in hs:
    h.remove()
basis = []
for i in range(L):
    mu = (S[i] / n[i]).float()
    e, V = torch.linalg.eigh(C[i] / n[i] - torch.outer(mu, mu))
    basis.append(V[:, -1024:].cpu())
    C[i] = None
torch.save(basis, f"{ROOT}/outbasis3.pt")
del C, S
torch.cuda.empty_cache()
routers = moe.build(lm, stats, rank=1024)
del stats
torch.save([{k: v.cpu() for k, v in r.items()} for r in routers], f"{ROOT}/routers3.pt")
for r, U in zip(routers, basis):
    r["U"] = U.cuda()
say("router built")

val = {"raw": calib[-3:]}
vref = reference(lm, head, val)
test = data["test"]
if BUILD_ONLY:
    ref = None
elif os.path.exists(f"{ROOT}/ref.pt"):
    ref = {k: v[:2] for k, v in torch.load(f"{ROOT}/ref.pt").items()}
else:                                          # fresh sandbox: dense outputs on the two chunks that are used
    ref = reference(lm, head, {k: v[:2] for k, v in test.items()})


def tune(name, grid, full, patch_kw, targets):
    sens = []
    for i in range(L):
        row = []
        for e in grid:
            eps = [0.0] * L
            eps[i] = e
            p = moe.Patch(lm, routers, eps=eps, only={i}, **patch_kw)
            with p:
                r = evaluate(lm, head, val, vref)
            row.append((sum(p.log) / len(p.log), r["avg"]["kl"]))
        sens.append(row)
        if i % 13 == 0:
            say(name, "layer", i)
    out = []
    for target in targets:
        lo, hi = 1e-8, 10.0
        for _ in range(60):
            lam = (lo * hi) ** 0.5
            ch = [min([(full, 0.0, 0.0)] + [(u, k, e) for (u, k), e in zip(row, grid)],
                      key=lambda c: c[1] + lam * c[0]) for row in sens]
            if sum(c[0] for c in ch) / L > target:
                lo = lam
            else:
                hi = lam
        out.append(dict(target=target, eps=[c[2] for c in ch]))
    json.dump(out, open(f"{ROOT}/alloc3_{name}.json", "w"))
    say(name, "budgets allocated")
    return {t["target"]: t["eps"] for t in out}


# ---- benchmark pieces (identical to bench2.py)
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


def chat(text):
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                   tokenize=False, reasoning_effort="low")


@torch.no_grad()
def choice(subject, question, options):
    body = "\n".join(f"{c}. {t}" for c, t in zip("ABCDE", options))
    p = chat(f"The following is a multiple choice question about {subject}.\n\n"
             f"{question}\n\n{body}\n\nAnswer with the letter only.") + " to=user<|message|>"
    ids = tok(p, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)
    z = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
    return int(z[letters[: len(options)]].argmax())


def run_gsm(batch=20):
    tok.padding_side = "left"
    hit = 0
    for i in range(0, len(gsm), batch):
        rows = gsm[i:i + batch]
        enc = tok([chat(r["question"] + "\nEnd your reply with 'Answer: <number>'.") for r in rows],
                  add_special_tokens=False, return_tensors="pt", padding=True).to(DEV)
        out = model.generate(**enc, max_new_tokens=700, do_sample=False, eos_token_id=[200001, 200008],
                             pad_token_id=200018)
        for r, o in zip(rows, out[:, enc.input_ids.shape[1]:]):
            text = tok.decode(o[o != 200018]).split("to=user<|message|>")[-1].replace(",", "")
            found = re.findall(r"Answer:\D{0,8}?(-?\d+(?:\.\d+)?)", text) or re.findall(r"-?\d+(?:\.\d+)?", text)
            gold = float(r["answer"].split("####")[1].strip().replace(",", ""))
            hit += bool(found) and float(found[-1]) == gold
    return hit / len(gsm)


def bench(name, full, kw):
    if BUILD_ONLY:
        return
    p = moe.Patch(lm, routers, **kw)
    with p:
        r = evaluate(lm, head, test, ref, nchunks=2)["avg"]
        eps = kw.get("eps")
        if p.log:
            pruned = sum(1 for e in eps if e)
            used = (sum(p.log) / len(p.log) * pruned + full * (L - pruned)) / L
        else:
            used = kw.get("k", full)
        res = dict(preset=name, raw_kl=r["kl"], raw_top1=r["top1"], used=used)
        json.dump(res, open(f"{ROOT}/bench3_{name}.json", "w"))
        say("KL", name, {k: round(v, 4) for k, v in res.items() if isinstance(v, float)})
        pred = [choice("science", q["question"], q["choices"]["text"]) for q in arc]
        res["arc"] = sum(a == q["choices"]["label"].index(q["answerKey"]) for a, q in zip(pred, arc)) / len(arc)
        pred = [choice(q["subject"].replace("_", " "), q["question"], q["choices"]) for q in mmlu]
        res["mmlu"] = sum(a == q["answer"] for a, q in zip(pred, mmlu)) / len(mmlu)
        res["gsm8k"] = run_gsm()
    json.dump(res, open(f"{ROOT}/bench3_{name}.json", "w"))
    say("RESULT", name, {k: round(v, 4) for k, v in res.items() if isinstance(v, float)})


EXP = dict(mode="experts", router="sketch", rank=1024, unc=0.3, tail=1024, k=4)
NEU = dict(mode="neurons", router="gate", rank=1024, unc=0.5)
eps = tune("experts", [0.6, 0.3, 0.1, 0.03, 0.005], 4.0, EXP, [2.0, 2.5, 3.0])
for t in [3.0, 2.0, 2.5]:
    bench(f"experts-adaptive{t}", 4.0, dict(EXP, eps=eps[t]))
for k in [3, 2]:
    bench(f"experts-top{k}", 4.0, dict(EXP, k=k))
eps = tune("neurons", [0.2, 0.1, 0.05, 0.02, 0.005], 1.0, NEU, [0.5, 0.6])
for t in [0.6, 0.5]:
    bench(f"neurons{int(t * 100)}", 1.0, dict(NEU, eps=eps[t], frac=1.0))   # frac=1: layers with eps=0 stay whole
say("RAW_DONE")
