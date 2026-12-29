"""Does giving special tokens (BOS, turn markers) the full FFN repair the recalibrated checkpoint?"""
import json, random, torch
from common import *
import sketchroute as sr

model, tok = sr.load(f"{ROOT}/muse-glimmer-sketchroute-v2")
lm, head = model.model.language_model, model.lm_head
test = build_data(tok)["test"]
ref = torch.load(f"{ROOT}/ref.pt")
seqs = torch.load(f"{ROOT}/chat_seqs.pt")
random.Random(2).shuffle(seqs)
flat = torch.cat(seqs[::16])
chat = {"chat": flat[: len(flat) // 2048 * 2048].view(-1, 2048)[2:6]}
sr.set_routing(model, preset="exact")
chat_ref = reference(lm, head, chat)


def pre(mod, args, kwargs):
    ids = kwargs.get("input_ids", args[0] if args else None)
    for m in sr.mlps(model):
        m.force = ids.reshape(-1) >= 200000


for name in ["experts-adaptive3.0", "experts-adaptive2.0", "experts-top3", "neurons60"]:
    for forced in [False, True]:
        h = lm.register_forward_pre_hook(pre, with_kwargs=True) if forced else None
        row = {}
        for label, data, r in [("raw", test, ref), ("chat", chat, chat_ref)]:
            sr.set_routing(model, preset=name)
            for m in sr.mlps(model):
                m.force = None
            a = evaluate(lm, head, data, r, nchunks=2 if label == "raw" else None)["avg"]
            row[label] = (round(a["kl"], 4), round(a["top1"], 4))
        if h:
            h.remove()
        print(name, "forced" if forced else "plain", row, flush=True)
print("DIAG3_DONE", flush=True)
