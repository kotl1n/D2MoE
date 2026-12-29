"""v2 checkpoint: sanity (exact vs dense) and the budget each preset really spends on raw and chat text."""
import json, random, torch
from common import *
import sketchroute as sr

model, tok = sr.load(f"{ROOT}/muse-glimmer-sketchroute-v2")
lm, head = model.model.language_model, model.lm_head
test = build_data(tok)["test"]
ref = torch.load(f"{ROOT}/ref.pt")
seqs = torch.load(f"{ROOT}/chat_seqs.pt")
random.Random(2).shuffle(seqs)                      # same order as recal.py
flat = torch.cat(seqs[::16])
chat = {"chat": flat[: len(flat) // 2048 * 2048].view(-1, 2048)[2:6]}   # held out from calibration and tuning
sr.set_routing(model, preset="exact")
chat_ref = reference(lm, head, chat)

out = {}
for name in ["exact", "experts-adaptive3.0", "experts-adaptive2.5", "experts-adaptive2.0", "neurons60", "neurons50"]:
    out[name] = {}
    for label, data, r in [("raw", test, ref), ("chat", chat, chat_ref)]:
        sr.set_routing(model, preset=name)
        for m in sr.mlps(model):
            m.count = True
        a = evaluate(lm, head, data, r, nchunks=2 if label == "raw" else None)["avg"]
        used = [m.stat[0] / m.stat[1] for m in sr.mlps(model) if m.stat[1]]
        full = 4.0 if name.startswith("experts") else 1.0
        out[name][label] = dict(kl=a["kl"], top1=a["top1"], used=sum(used) / 52 if used else full)
    print(name, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out[name].items()}, flush=True)
    json.dump(out, open(f"{ROOT}/diag_v2.json", "w"))
print("DIAG_DONE", flush=True)
