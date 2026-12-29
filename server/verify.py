"""Load the exported checkpoint from disk and measure every preset with real sparse dispatch."""
import json, time, torch
from common import *
import sketchroute as sr

presets = {"exact": {"mode": "experts", "k": 4, "eps": 0.0, "tail": False}}
for k in [1, 2, 3]:
    presets[f"experts-top{k}"] = {"mode": "experts", "k": k, "eps": 0.0, "unc": 0.3, "tail": True}
for r in json.load(open(f"{ROOT}/results5.json")):
    presets[f"experts-adaptive{r['target']}"] = {"mode": "experts", "k": 4, "eps": r["eps"], "unc": 0.3, "tail": True}
for r in json.load(open(f"{ROOT}/results4.json")):
    if r["target"] in (0.4, 0.5, 0.6):
        presets[f"neurons{int(r['target'] * 100)}"] = {"mode": "neurons", "eps": r["eps"], "unc": 0.5}
json.dump(presets, open(f"{ROOT}/muse-glimmer-sketchroute/routing.json", "w"))

model, tok = sr.load(f"{ROOT}/muse-glimmer-sketchroute")
lm, head = model.model.language_model, model.lm_head
data = build_data(tok)
test = data["test"]
ref = torch.load(f"{ROOT}/ref.pt")
speed_ids = test["en"][:4].to(DEV)
out = []


def speed():
    with torch.no_grad():
        for _ in range(2):
            torch.cuda.synchronize()
            t = time.time()
            for row in speed_ids:
                lm(input_ids=row[None], use_cache=False)
            torch.cuda.synchronize()
            dt = time.time() - t
    return speed_ids.numel() / dt


for name in presets:
    sr.set_routing(model, preset=name)
    r = evaluate(lm, head, test, ref)          # all test chunks
    used = None
    if name != "exact":
        used = sum(m.stat[0] / m.stat[1] for m in sr.mlps(model) if m.stat[1]) / 52
    sr.set_routing(model, preset=name)
    tps = speed()
    out.append(dict(preset=name, used=used, tok_per_s=tps, res=r))
    a = r["avg"]
    print(f"{name:26s} used={used} top1={a['top1']:.4f} kl={a['kl']:.4f} ce={a['ce']:.3f} "
          f"(dense {a['ce_dense']:.3f}) prefill {tps:.0f} tok/s", flush=True)
    json.dump(out, open(f"{ROOT}/verify.json", "w"), indent=1)

sr.set_routing(model, preset="experts-top3")
msg = tok.apply_chat_template([{"role": "user", "content": "Объясни в трёх предложениях, что такое mixture of experts."}],
                              add_generation_prompt=True, return_tensors="pt", return_dict=True,
                              reasoning_effort="low")
for name in ["exact", "experts-top3", "experts-top2", "neurons50"]:
    if name not in presets:
        continue
    sr.set_routing(model, preset=name)
    g = model.generate(**msg.to(DEV), max_new_tokens=200, do_sample=False)
    print(f"--- {name}\n" + tok.decode(g[0, msg['input_ids'].shape[1]:]), flush=True)
print("ALLDONE", flush=True)
