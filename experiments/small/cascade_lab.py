"""Offline: Bayes scoring + compensation variants, measured as FFN output error on held-out tokens.

    python -I cascade_lab.py /home/user/cache/qwen3/inputs.pt
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from router_lab import CORE, Layer  # noqa: E402

torch.set_num_threads(2)
QUAD = {3: ([-1.7320508, 0.0, 1.7320508], [1 / 6, 2 / 3, 1 / 6]),
        5: ([-2.8569700, -1.3556262, 0.0, 1.3556262, 2.8569700], [0.0112574, 0.2220759, 0.5333333, 0.2220759, 0.0112574])}


def bayes(L, g, u, vg, vu, cgu, points=5):
    """Posterior mean of a neuron's activation and expected squared deviation from the calibration mean."""
    sd_g = vg.sqrt()
    slope = cgu / vg.clamp_min(1e-12)
    cond = (vu - cgu * slope).clamp_min(0)
    mean = energy = 0
    for x, w in zip(*QUAD[points]):
        sg = F.silu(g + sd_g * x)
        mu = u + slope * (sd_g * x)
        mean = mean + w * sg * mu
        energy = energy + w * (sg ** 2 * (mu ** 2 + cond) - 2 * L.m * sg * mu + L.m ** 2)
    return mean, energy * L.dn ** 2


def evaluate(L, D, a_true, keep_idx, fill):
    """Output error / output variance when the neurons outside keep_idx are replaced by `fill` (T x N)."""
    out = fill.clone()
    out.scatter_(1, keep_idx, a_true.gather(1, keep_idx))
    err = ((out - a_true) @ D.T).pow(2).sum(1).mean()
    y = a_true @ D.T
    return (err / (y - y.mean(0)).pow(2).sum(1).mean()).item()


def select(L, score, frac):
    s = score.clone()
    s[:, L.core] = float("inf")
    return s.topk(round(frac * L.N), 1).indices


def main(path):
    blob = torch.load(path)
    layers = sorted(blob["x"]["fit"])
    table = {}
    for i in layers:
        L = Layer(blob["x"]["fit"][i], blob["x"]["test"][i], blob["w"][i])
        D = blob["w"][i]["down_proj"]
        x = L.x_test
        g_true, u_true = x @ L.G.T, x @ L.U.T
        a = F.silu(g_true) * u_true
        mfill = L.m.expand_as(a)

        def add(name, frac, keep, fill, extra=0.0):
            table.setdefault((frac, name), []).append((evaluate(L, D, a, keep, fill), extra))

        for frac in (0.6, 0.8):
            add("oracle, mean fill", frac, select(L, L.E_test, frac), mfill)
        for rank in (64, 128, 256):
            P, Q, vg, vu, cgu = L.sketch(rank, "dn")
            g, u = L.sketch_acts(x, P, Q)
            cost = rank * (L.H + 2 * L.N) / (3 * L.N * L.H)
            ahat = F.silu(g) * u
            plain = (((ahat - L.m) ** 2 + 0.3 * (F.silu(g) ** 2 * vu + u ** 2 * vg + vg * vu)) * L.dn ** 2)
            mean5, en5 = bayes(L, g, u, vg, vu, cgu, 5)
            mean3, en3 = bayes(L, g, u, vg, vu, cgu, 3)
            # residual variance that follows the input: share of x outside the sketch, per token
            Sig = L.C + torch.eye(L.H) * (L.C.diagonal().mean() * 1e-4)
            z = x @ P.T
            back = torch.linalg.lstsq(P.T, torch.eye(L.H)).solution if False else None
            Vr_back = Sig @ P.T                                     # H x r: the sketch reconstruction x ~= Vr_back z
            res = (x - z @ Vr_back.T).pow(2).sum(1)
            res_fit = (L.x_fit - (L.x_fit @ P.T) @ Vr_back.T).pow(2).sum(1).mean()
            rho = (res / res_fit)[:, None]
            mean_t, en_t = [], []
            for s in range(0, len(x), 512):
                r = rho[s:s + 512]
                mm, ee = bayes(L, g[s:s + 512], u[s:s + 512], vg * r, vu * r, cgu * r, 5)
                mean_t.append(mm)
                en_t.append(ee)
            mean_t, en_t = torch.cat(mean_t), torch.cat(en_t)
            for frac in (0.6, 0.8):
                add(f"r{rank} plain, mean fill", frac, select(L, plain, frac), mfill, cost)
                add(f"r{rank} plain, sketch fill (tail)", frac, select(L, plain, frac), ahat, cost)
                add(f"r{rank} bayes5, mean fill", frac, select(L, en5, frac), mfill, cost)
                add(f"r{rank} bayes5, posterior fill", frac, select(L, en5, frac), mean5, cost)
                add(f"r{rank} bayes3, posterior fill", frac, select(L, en3, frac), mean3, cost)
                add(f"r{rank} bayes5 token-var, posterior fill", frac, select(L, en_t, frac), mean_t, cost)
                # cascade: exact gate for the top candidates, then re-score them with u still uncertain
                for extra in (0.1, 0.25):
                    cand = select(L, en_t, min(1.0, frac + extra))
                    sd = (vu - cgu ** 2 / vg.clamp_min(1e-12)).clamp_min(0)
                    slope = cgu / vg.clamp_min(1e-12)
                    gc = g_true.gather(1, cand)
                    uc = u.gather(1, cand) + slope[cand] * (gc - g.gather(1, cand))
                    mean_c = F.silu(gc) * uc
                    en_c = (F.silu(gc) ** 2 * (uc ** 2 + (sd[None] * rho)[torch.arange(len(x))[:, None], cand])
                            - 2 * L.m[cand] * mean_c + L.m[cand] ** 2) * L.dn[cand] ** 2
                    score = torch.full_like(en_t, -1.0)
                    score.scatter_(1, cand, en_c)
                    fill = mean_t.clone()
                    fill.scatter_(1, cand, mean_c)
                    add(f"r{rank} cascade +{extra:.0%} exact gate", frac, select(L, score, frac), fill, cost + extra / 3)
        print("layer", i, "done", flush=True)

    for frac in (0.6, 0.8):
        print(f"\n== active {frac:.0%}: FFN output error / output variance (mean over layers) ==")
        rows = sorted((sum(e for e, c in v) / len(v), sum(c for e, c in v) / len(v), n)
                      for (f, n), v in table.items() if f == frac)
        for e, c, n in rows:
            print(f"  {e:.4f}  router cost {c:6.1%}  {n}")


if __name__ == "__main__":
    main(sys.argv[1])
