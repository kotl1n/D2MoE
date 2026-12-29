"""Offline: what should the second look compute for the candidates -- the gate, `up`, or both?

Same extra multiply-adds in every variant (a share c of neurons x H): exact gate or exact up for c extra
candidates, or both for c/2 (then candidates are scored exactly).

    python -I cascade_type_lab.py /home/user/cache/qwen3/inputs.pt
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade_lab import bayes, evaluate, select  # noqa: E402
from router_lab import Layer  # noqa: E402

torch.set_num_threads(4)


def main(path):
    blob = torch.load(path)
    layers = sorted(blob["x"]["fit"])
    table = {}
    for i in layers:
        L = Layer(blob["x"]["fit"][i], blob["x"]["test"][i], blob["w"][i])
        D = blob["w"][i]["down_proj"]
        x = L.x_test[::2]
        g_true, u_true = x @ L.G.T, x @ L.U.T
        a = F.silu(g_true) * u_true
        for rank in (64, 128):
            P, Q, vg, vu, cgu = L.sketch(rank, "dn")
            g, u = L.sketch_acts(x, P, Q)
            mean, energy = bayes(L, g, u, vg, vu, cgu, 3)
            slope_u = cgu / vg                      # E[u | g] slope, E[g | u] slope
            slope_g = cgu / vu
            for frac in (0.45, 0.6):
                add = lambda name, out_keep, fill: table.setdefault((frac, rank, name), []).append(
                    evaluate(L, D, a, out_keep, fill))
                add("no second look", select(L, energy, frac), mean)
                for c in (0.1, 0.25):
                    for kind in ("gate", "up", "both"):
                        cand = select(L, energy, min(1.0, frac + (c if kind != "both" else c / 2)))
                        if kind == "gate":
                            gc = g_true.gather(1, cand)
                            uc = u.gather(1, cand) + slope_u[cand] * (gc - g.gather(1, cand))
                            var = (vu - cgu * slope_u).clamp_min(0)[cand]
                            mc = F.silu(gc) * uc
                            ec = F.silu(gc) ** 2 * var + (mc - L.m[cand]) ** 2
                        elif kind == "up":
                            uc = u_true.gather(1, cand)
                            gc = g.gather(1, cand) + slope_g[cand] * (uc - u.gather(1, cand))
                            cond = (vg - cgu * slope_g).clamp_min(1e-12)
                            sd = cond.sqrt()[cand]
                            m1 = (F.silu(gc - 1.7320508 * sd) + 4 * F.silu(gc) + F.silu(gc + 1.7320508 * sd)) / 6
                            m2 = (F.silu(gc - 1.7320508 * sd) ** 2 + 4 * F.silu(gc) ** 2
                                  + F.silu(gc + 1.7320508 * sd) ** 2) / 6
                            mc = m1 * uc
                            ec = m2 * uc ** 2 - 2 * L.m[cand] * mc + L.m[cand] ** 2
                        else:
                            mc = a.gather(1, cand)
                            ec = (mc - L.m[cand]) ** 2
                        score = torch.full_like(energy, -1.0).scatter_(1, cand, ec * L.dn[cand] ** 2)
                        fill = mean.clone().scatter_(1, cand, mc)
                        add(f"{kind:4s} +{c:.0%}", select(L, score, frac), fill)
        print("layer", i, "done", flush=True)
    for frac in (0.45, 0.6):
        for rank in (64, 128):
            print(f"\n== active {frac:.0%}, rank {rank}: FFN output error / output variance ==")
            rows = sorted((sum(v) / len(v), n) for (f, r, n), v in table.items() if f == frac and r == rank)
            for v, n in rows:
                print(f"  {v:.4f}  {n}")


if __name__ == "__main__":
    main(sys.argv[1])
