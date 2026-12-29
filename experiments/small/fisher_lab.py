"""Is the diagonal Fisher information a better neuron weight than the down-column norm?

F_n = E[(d loss / d a_n)^2], loss = NLL of labels sampled from the model itself, over calibration text.
KL caused by replacing a_n with its mean is then ~ 1/2 F_n (a_n - m_n)^2, instead of ~ |d_n|^2 (a_n - m_n)^2.

    python -I fisher_lab.py /home/user/models/qwen3-0.6b /home/user/cache/qwen3
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D                                   # noqa: E402
from d2moe import blocks as B                      # noqa: E402

t0 = time.time()
say = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


def fisher(model, mlps, rows, seed=0):
    """Diagonal Fisher of the neuron activations (the inputs of down_proj)."""
    acc = [0.0] * len(mlps)
    keep = {}

    def pre(i):
        def f(mod, args):
            a = args[0]
            if not a.requires_grad:
                a = a.requires_grad_(True)
            a.retain_grad()
            keep[i] = a
            return (a,)
        return f

    handles = [m.down_proj.register_forward_pre_hook(pre(i)) for i, m in enumerate(mlps)]
    gen = torch.Generator().manual_seed(seed)
    count = 0
    with torch.enable_grad():
        for row in rows:
            logits = model(input_ids=row[None], use_cache=False).logits[0]
            probs = F.softmax(logits.detach().float(), -1)
            labels = torch.multinomial(probs, 1, generator=gen)[:, 0]
            F.cross_entropy(logits.float(), labels, reduction="sum").backward()
            for i, a in keep.items():
                acc[i] = acc[i] + a.grad[0].float().pow(2).sum(0)
            count += len(row)
            keep.clear()
    for h in handles:
        h.remove()
    return [x / count for x in acc]


def main():
    model_dir, cache = sys.argv[1], Path(sys.argv[2])
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    model.requires_grad_(False)
    base = model.model
    mlps = [l.mlp for l in base.layers]
    data = D.build(tok)
    path = cache / "fisher.pt"
    if path.exists():
        fish = torch.load(path)
    else:
        rows = data["calib"][:24, :256]
        fish = fisher(model, mlps, rows)
        torch.save(fish, path)
    say("fisher ready")
    routers = torch.load(cache / "routers_tc.pt", weights_only=False)
    layouts = torch.load(sorted(cache.glob("layouts_*n1*.pt"))[0], weights_only=False)["n1"]
    with torch.no_grad():
        refs = [F.log_softmax(model.lm_head(base(input_ids=r[None], use_cache=False).last_hidden_state[0]), -1)
                for v in data["test"].values() for r in v[:2]]
        rows = [r for v in data["test"].values() for r in v[:2]]

        def kl(rs, router, frac):
            p = B.BlockPatch(mlps, layouts, rs, name="n1", router=router, rank=128, frac=frac, comp="none" if router == "oracle" else "tail",
                             bases=bases, tail=256)
            tot = agree = n = 0
            with p:
                for row, ref in zip(rows, refs):
                    lp = F.log_softmax(model.lm_head(base(input_ids=row[None], use_cache=False).last_hidden_state[0]), -1)
                    tot += (ref.exp() * (ref - lp)).sum().item()
                    agree += (lp.argmax(-1) == ref.argmax(-1)).sum().item()
                    n += len(row)
            return tot / n, agree / n, sum(p.used) / len(p.used)

        bases = torch.load(cache / "bases.pt", weights_only=False)
        variants = {"down norm": routers,
                    "fisher": [dict(r, dn=f.sqrt()) for r, f in zip(routers, fish)],
                    "fisher^0.25 * norm^0.5": [dict(r, dn=f.pow(0.25) * r["dn"].sqrt()) for r, f in zip(routers, fish)]}
        nc = layouts[0]["n_core"]
        N = layouts[0]["n_core"] + layouts[0]["n_blocks"]
        for active in (0.45, 0.6):
            frac = (active * N - nc) / (N - nc)
            for name, rs in variants.items():
                for router in ("oracle", "sketch"):
                    k, t, u = kl(rs, router, frac)
                    say(f"active {active:.2f} {router:6s} weight={name:24s} KL {k:.4f} top1 {t:.3f} used {u:.3f}")
    say("FISHER_DONE")


if __name__ == "__main__":
    main()
