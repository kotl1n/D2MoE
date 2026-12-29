"""Do chat special tokens distort the calibration statistics (second moments and per-neuron means)?"""
import random, torch, torch.nn.functional as F
from common import *

lm, head, tok = load()
data = build_data(tok)
seqs = torch.load(f"{ROOT}/chat_seqs.pt")
random.Random(2).shuffle(seqs)
pack = lambda items: (lambda f: f[: len(f) // 2048 * 2048].view(-1, 2048))(torch.cat(items))
chat = pack([s for i, s in enumerate(seqs) if i % 16])[:32]
raw = data["calib"][:16]
L = len(lm.layers)
cur = {}


def hook(i):
    def f(mod, args, out):
        x = args[0].reshape(-1, 6656)
        cur[i] = (F.silu(mod.gate_proj(x)) * mod.up_proj(x)).float(), x.float().pow(2).sum(1)
    return f


hs = [l.mlp.register_forward_hook(hook(i)) for i, l in enumerate(lm.layers)]
dn2 = [l.mlp.down_proj.weight.float().pow(2).sum(0) for l in lm.layers]
S = {k: [torch.zeros(19968, device="cuda", dtype=torch.float64) for _ in range(L)] for k in ["raw", "chat", "chat_plain"]}
n = {k: 0 for k in S}
xx = {"special": 0.0, "plain": 0.0}
cnt = {"special": 0, "plain": 0}
for label, chunks in [("raw", raw), ("chat", chat)]:
    for row in chunks:
        lm(input_ids=row[None].cuda(), use_cache=False)
        plain = (row < 200000).cuda()          # special tokens (BOS, turn markers) have ids >= 200000
        for i in range(L):
            a, x2 = cur[i]
            S[label][i] += a.sum(0, dtype=torch.float64)
            if label == "chat":
                S["chat_plain"][i] += a[plain].sum(0, dtype=torch.float64)
                xx["special"] += x2[~plain].sum().item()
                xx["plain"] += x2[plain].sum().item()
                cnt["special"] += int((~plain).sum())
                cnt["plain"] += int(plain.sum())
        n[label] += len(row)
        if label == "chat":
            n["chat_plain"] += int(plain.sum())
share = cnt["special"] / (cnt["special"] + cnt["plain"])
print(f"special tokens: {share:.2%} of chat tokens, {xx['special'] / (xx['special'] + xx['plain']):.2%} of the "
      f"FFN input energy", flush=True)
means = {k: [(S[k][i] / n[k]).float() for i in range(L)] for k in S}

held = {"raw": data["test"]["en"][:2], "chat": pack(seqs[::16])[2:6]}
for where, chunks in held.items():
    err = {k: 0.0 for k in means}
    for row in chunks:
        lm(input_ids=row[None].cuda(), use_cache=False)
        plain = (row < 200000).cuda()
        for i in range(L):
            a = cur[i][0][plain]
            for k in means:
                err[k] += (((a - means[k][i]) ** 2) * dn2[i]).sum(1).mean().item()
    best = min(err.values())
    print(f"error of replacing neurons by their mean, held-out {where}: "
          + ", ".join(f"{k} means x{v / best:.3f}" for k, v in err.items()), flush=True)
print("DIAG2_DONE", flush=True)
