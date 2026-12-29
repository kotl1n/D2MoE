"""Calibration / test text and question sets for small-model experiments (all from GitHub or AI2)."""
import glob
import json
import random
import sysconfig
from pathlib import Path

import torch

DATA = Path("/home/user/data")


def wiki(split):
    text = (DATA / f"wiki_{split}.txt").read_text().replace(" <unk>", "").replace(" @-@ ", "-")
    for doc in text.split("\n = "):
        yield doc


def code(part, parts=3):
    files = sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/**/*.py", recursive=True))
    random.Random(0).shuffle(files)
    for p in files[part::parts]:                      # disjoint file sets per split
        yield open(p, errors="ignore").read()


def chat(tok, split, start=0):
    rows = [json.loads(l) for l in open(DATA / f"gsm8k_{split}.jsonl")][start:]
    for r in rows:
        answer = r["answer"].replace("<<", "[").replace(">>", "]")
        yield tok.apply_chat_template([{"role": "user", "content": r["question"]},
                                       {"role": "assistant", "content": answer}], tokenize=False)


def chunks(tok, texts, n, length, skip=0):
    """n token chunks of `length`, each starting on a document boundary."""
    out, buf, skipped = [], [], 0
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    for text in texts:
        buf += tok(text, add_special_tokens=False).input_ids
        while len(buf) >= length - 1:
            if skipped < skip:
                skipped += 1
            else:
                out.append([bos] + buf[: length - 1])
            buf = []
            if len(out) == n:
                return torch.tensor(out)
    raise ValueError(f"not enough text for {n} chunks")


def build(tok, length=384):
    calib = torch.cat([chunks(tok, wiki("train"), 28, length), chunks(tok, code(0), 20, length),
                       chunks(tok, chat(tok, "train"), 20, length)])
    reg = torch.cat([chunks(tok, wiki("train"), 16, length, skip=40), chunks(tok, code(0), 12, length, skip=30),
                     chunks(tok, chat(tok, "train", 1000), 12, length)])
    val = torch.cat([chunks(tok, wiki("train"), 2, length, skip=80), chunks(tok, code(0), 2, length, skip=60),
                     chunks(tok, chat(tok, "train", 3000), 2, length)])
    test = {"wiki": chunks(tok, wiki("valid"), 4, length), "code": chunks(tok, code(1), 4, length),
            "chat": chunks(tok, chat(tok, "test"), 4, length)}
    perm = torch.randperm(len(calib), generator=torch.Generator().manual_seed(1))
    return dict(calib=calib[perm], reg=reg, val=val, test=test)


def arc(n, seed=3):
    path = next(DATA.glob("arc/*/ARC-Challenge/ARC-Challenge-Test.jsonl"))
    rows = [json.loads(l) for l in open(path)]
    out = []
    for r in random.Random(seed).sample(rows, n):
        labels = [c["label"] for c in r["question"]["choices"]]
        out.append(dict(question=r["question"]["stem"], options=[c["text"] for c in r["question"]["choices"]],
                        answer=labels.index(r["answerKey"])))
    return out


def gsm(n, seed=0):
    rows = [json.loads(l) for l in open(DATA / "gsm8k_test.jsonl")]
    return [dict(question=r["question"], answer=float(r["answer"].split("####")[1].strip().replace(",", "")))
            for r in random.Random(seed).sample(rows[300:], n)]         # rows[:300] may feed the chat test chunks
