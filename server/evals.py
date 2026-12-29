"""Muse benchmarks (same questions as recal_raw.py / recal_k6.py): ARC-Challenge, MMLU, GSM8K."""
import collections
import random
import re

import torch
from datasets import load_dataset


class Benchmarks:
    def __init__(self, model, tok, device="cuda"):
        self.model, self.tok, self.device = model, tok, device
        mm = load_dataset("cais/mmlu", "all", split="test")
        rng = random.Random(0)
        by = collections.defaultdict(list)
        for i, s in enumerate(mm["subject"]):
            by[s].append(i)
        self.mmlu = [mm[i] for s in sorted(by) for i in rng.sample(by[s], 10)]
        gsm = load_dataset("openai/gsm8k", "main", split="test")
        self.gsm = [gsm[i] for i in rng.sample(range(len(gsm)), 40)]
        arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        self.arc = [arc[i] for i in random.Random(3).sample(range(len(arc)), 300)]
        self.letters = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDE"]

    def chat(self, text):
        return self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                            tokenize=False, reasoning_effort="low")

    @torch.no_grad()
    def choice(self, subject, question, options):
        body = "\n".join(f"{c}. {t}" for c, t in zip("ABCDE", options))
        p = self.chat(f"The following is a multiple choice question about {subject}.\n\n"
                      f"{question}\n\n{body}\n\nAnswer with the letter only.") + " to=user<|message|>"
        ids = self.tok(p, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        z = self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        return int(z[self.letters[: len(options)]].argmax())

    def run_arc(self):
        pred = [self.choice("science", q["question"], q["choices"]["text"]) for q in self.arc]
        return sum(a == q["choices"]["label"].index(q["answerKey"]) for a, q in zip(pred, self.arc)) / len(self.arc)

    def run_mmlu(self):
        pred = [self.choice(q["subject"].replace("_", " "), q["question"], q["choices"]) for q in self.mmlu]
        return sum(a == q["answer"] for a, q in zip(pred, self.mmlu)) / len(self.mmlu)

    @torch.no_grad()
    def run_gsm(self, batch=20):
        tok = self.tok
        tok.padding_side = "left"
        hit = 0
        for i in range(0, len(self.gsm), batch):
            rows = self.gsm[i:i + batch]
            enc = tok([self.chat(r["question"] + "\nEnd your reply with 'Answer: <number>'.") for r in rows],
                      add_special_tokens=False, return_tensors="pt", padding=True).to(self.device)
            out = self.model.generate(**enc, max_new_tokens=700, do_sample=False, eos_token_id=[200001, 200008],
                                      pad_token_id=200018)
            for r, o in zip(rows, out[:, enc.input_ids.shape[1]:]):
                text = tok.decode(o[o != 200018]).split("to=user<|message|>")[-1].replace(",", "")
                found = re.findall(r"Answer:\D{0,8}?(-?\d+(?:\.\d+)?)", text) or re.findall(r"-?\d+(?:\.\d+)?", text)
                gold = float(r["answer"].split("####")[1].strip().replace(",", ""))
                hit += bool(found) and float(found[-1]) == gold
        return hit / len(self.gsm)
