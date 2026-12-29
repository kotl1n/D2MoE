
import glob, json
from safetensors import safe_open
from safetensors.torch import save_file
out = {}
idx = json.load(open("/marimo/moe/base/model.safetensors.index.json"))["weight_map"]
for k, f in idx.items():
    if "language_model" not in k and ".mlp." in k:
        with safe_open("/marimo/moe/base/" + f, "pt") as h:
            out[k] = h.get_tensor(k)
save_file(out, "/marimo/moe/muse-glimmer-sketchroute/model-13.safetensors", metadata={"format": "pt"})
print("vision tensors added:", len(out), list(out)[:2])
