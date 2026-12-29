"""Write the converted MoE checkpoint: weights regrouped into core + experts, router, routing presets."""
import json, os, shutil, sys, torch
from safetensors.torch import save_file
from common import *
import sketchroute as sr

RANK = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
TAIL = RANK
TAG = sys.argv[2] if len(sys.argv) > 2 else ""     # "v2" -> routers2.pt, "v3" -> routers3.pt
N_ = TAG[1:]
OUT = f"{ROOT}/muse-glimmer-sketchroute" + (f"-{TAG}" if TAG else "")
os.makedirs(OUT, exist_ok=True)

from transformers import AutoModelForImageTextToText
model = AutoModelForImageTextToText.from_pretrained(f"{ROOT}/base", dtype=torch.bfloat16, device_map="cpu")
lm = model.model.language_model
lm._lm_head = model.lm_head
apply_lora(lm)              # on CPU, so the export can run beside an experiment
del lm._lm_head

routers = torch.load(f"{ROOT}/routers{N_}.pt")
basis = torch.load(f"{ROOT}/outbasis{N_}.pt")
state = {k: v for k, v in model.state_dict().items() if not ("language_model." in k and ".mlp." in k)}

for i, (layer, r, U) in enumerate(zip(lm.layers, routers, basis)):
    g = r["group"]
    perm = torch.cat([(g == e).nonzero().squeeze(1) for e in range(-1, sr.K)])
    assert len(perm) == sr.N and (g == -1).sum() == sr.CORE
    mlp = layer.mlp
    gate, up, down = mlp.gate_proj.weight[perm], mlp.up_proj.weight[perm], mlp.down_proj.weight[:, perm]
    pre = f"model.language_model.layers.{i}.mlp."
    start = 0
    for name, n in zip(["core"] + [f"experts.{e}" for e in range(sr.K)], sr.SIZES):
        state[f"{pre}{name}.gate_proj.weight"] = gate[start:start + n].clone()
        state[f"{pre}{name}.up_proj.weight"] = up[start:start + n].clone()
        state[f"{pre}{name}.down_proj.weight"] = down[:, start:start + n].clone()
        start += n
    Q, tv = r["Q"][:, -RANK:], r["tv"]
    both = torch.cat([perm, perm + sr.N])
    Ud = U[:, -TAIL:].to(DEV)
    down_f = down.float().to(DEV)
    mean = r["m"][perm]
    state[pre + "router_in"] = r["P"][-RANK:].clone()
    state[pre + "router_out"] = Q[both].to(torch.bfloat16)
    state[pre + "resvar"] = (tv - (Q * Q).sum(1)).clamp_min(0)[both]
    state[pre + "mean_act"] = mean.clone()
    state[pre + "down_norm"] = r["dn"][perm].clone()
    state[pre + "bias"] = (down_f @ mean.to(DEV)).cpu()
    state[pre + "tail_in"] = (Ud.T @ down_f).to(torch.bfloat16).cpu()
    state[pre + "tail_out"] = Ud.to(torch.bfloat16).cpu()
    mlp.gate_proj.weight.data = mlp.up_proj.weight.data = mlp.down_proj.weight.data = torch.empty(0)

shard, size, n = {}, 0, 0
for k in list(state):
    shard[k] = state.pop(k).contiguous()
    size += shard[k].numel() * shard[k].element_size()
    if size > 5e9 or not state:
        save_file(shard, f"{OUT}/model-{n:02d}.safetensors", metadata={"format": "pt"})
        print("shard", n, round(size / 1e9, 2), "GB", flush=True)
        shard, size, n = {}, 0, n + 1

for f in os.listdir(f"{ROOT}/base"):
    if f.endswith((".json", ".jinja", ".md")) and f != "model.safetensors.index.json":
        shutil.copy(f"{ROOT}/base/{f}", f"{OUT}/{f}")
shutil.copy(f"{ROOT}/sketchroute.py", f"{OUT}/sketchroute.py")
json.dump({"rank": RANK, "tail": TAIL, "core_neurons": sr.CORE, "expert_neurons": sr.EXPERT, "experts": sr.K},
          open(f"{OUT}/sketchroute.json", "w"), indent=1)

if TAG:
    presets = {"exact": {"mode": "experts", "k": 4, "eps": 0.0, "tail": False}}
    for k in [1, 2, 3]:
        presets[f"experts-top{k}"] = {"mode": "experts", "k": k, "eps": 0.0, "unc": 0.3, "tail": True}
    for r in json.load(open(f"{ROOT}/alloc{N_}_experts.json")):
        presets[f"experts-adaptive{r['target']}"] = {"mode": "experts", "k": 4, "eps": r["eps"], "unc": 0.3, "tail": True}
    neu = f"{ROOT}/alloc{N_}_neurons.json"          # may not exist yet
    for r in (json.load(open(neu)) if os.path.exists(neu) else []):
        presets[f"neurons{int(r['target'] * 100)}"] = {"mode": "neurons", "eps": r["eps"], "unc": 0.5}
    json.dump(presets, open(f"{OUT}/routing.json", "w"))
print("EXPORTED", flush=True)
