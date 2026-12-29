"""Cache FFN inputs of a few layers (fit / test tokens) for offline router experiments.

    python -I collect.py /home/user/models/qwen3-0.6b /home/user/cache/qwen3/inputs.pt
"""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

LAYERS = [2, 8, 14, 20, 26]


@torch.no_grad()
def main():
    model_dir, out = sys.argv[1], sys.argv[2]
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval().model
    data = D.build(tok)
    splits = {"fit": torch.cat([data["calib"][:40], data["reg"]]), "test": torch.cat(list(data["test"].values()))}
    store = {s: {i: [] for i in LAYERS} for s in splits}
    current = {}

    def hook(i):
        return lambda m, args, out: store[current["s"]][i].append(args[0][0, 1:].half().clone())

    for i in LAYERS:
        model.layers[i].mlp.register_forward_hook(hook(i))
    for s, rows in splits.items():
        current["s"] = s
        for r in rows:
            model(input_ids=r[None], use_cache=False)
    weights = {i: {k: getattr(model.layers[i].mlp, k).weight.detach().clone()
                   for k in ("gate_proj", "up_proj", "down_proj")} for i in LAYERS}
    torch.save(dict(x={s: {i: torch.cat(v) for i, v in d.items()} for s, d in store.items()}, w=weights), out)
    print("saved", out, {s: len(store[s][LAYERS[0]]) for s in splits}, flush=True)


if __name__ == "__main__":
    main()
