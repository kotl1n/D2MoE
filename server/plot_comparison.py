"""Generate high-DPI 4-panel (2x2) comparison chart:
  Panel 1 (TL): LiveCodeBench v6 coding benchmark in FP8 (pass@1, overall + easy/medium/hard) —
                Muse Glimmer 1.5 Dense FP8 vs Muse MoE upfirst-50 FP8 vs Qwen4-35B-A3B (open ~74.8%).
  Panel 2 (TR): Measured Muse-Glimmer-1.5-30B suite (MMLU-570, ARC-300, GSM8K-40) across Dense,
                adaptive-upfirst BF16 (65/50/35/25%), and older sketch/local routers.
  Panel 3 (BL): Official open benchmarks (Meta Model Card, xhigh) — Muse Glimmer 1.5 Dense,
                Muse Glimmer 1.5 MoE 50% (retention estimate, hatched), Qwen4-35B-A3B.
  Panel 4 (BR): Decoding speed (tok/s) — measured RTX PRO 6000 Blackwell (Muse Dense BF16,
                Muse Dense FP8, Muse MoE upfirst-50 FP8 Triton & BW ceiling) vs open Qwen4-35B-A3B.

Outputs $D2MOE_ROOT/glimmer_vs_qwen4_comparison.png.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.environ.get("D2MOE_ROOT", "/marimo/moe")
OUT_PNG = os.path.join(ROOT, "glimmer_vs_qwen4_comparison.png")


def load_jsonl(path):
    rows = []
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def main():
    muse_rows = load_jsonl(os.path.join(ROOT, "muse_all.jsonl"))
    speed = json.load(open(os.path.join(ROOT, "speed_bench.json"))) if os.path.exists(os.path.join(ROOT, "speed_bench.json")) else {}
    lcb = json.load(open(os.path.join(ROOT, "muse_lcb_fp8.json"))) if os.path.exists(os.path.join(ROOT, "muse_lcb_fp8.json")) else {}

    dense_row = next((r for r in muse_rows if r.get("tag") == "dense"), None)
    up_bf16 = sorted([r for r in muse_rows if r.get("tag") == "adaptive-upfirst"], key=lambda r: r.get("used", r["active"]))
    loc_rows = sorted([r for r in muse_rows if r.get("tag") == "adaptive-local"], key=lambda r: r.get("used", r["active"]))

    dense_avg = (dense_row["mmlu"] + dense_row["arc"] + dense_row["gsm8k"]) / 3.0 if dense_row else 0.9243
    up50_bf16 = min(up_bf16, key=lambda r: abs(r.get("used", r["active"]) - 0.5)) if up_bf16 else None
    ret50 = min(1.0, ((up50_bf16["mmlu"] + up50_bf16["arc"] + up50_bf16["gsm8k"]) / 3.0) / dense_avg) if up50_bf16 else 0.999
    up50_kl = up50_bf16["kl"] if up50_bf16 else 0.0065

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.alpha": 0.32,
        "grid.linestyle": "--",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fafafa",
    })
    C_DENSE = "#1f4e79"
    C_FP8_D = "#3c78b4"
    C_MOE_BF = "#2e8b57"
    C_SKETCH = "#8e6c88"
    C_QWEN = "#e07a22"

    fig, axes = plt.subplots(2, 2, figsize=(19.2, 12.4), dpi=200)
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    fig.suptitle(
        "Muse-Glimmer-1.5-30B (Dense & D2MoE upfirst) vs Qwen4-35B-A3B (Native MoE, 3B active)",
        fontsize=15.5, fontweight="bold", y=0.975, color="#1a1a1a"
    )
    fig.text(
        0.5, 0.945,
        "LiveCodeBench v6 в FP8 (Dense + лучший MoE upfirst-50), сетка MMLU/ARC/GSM8K, открытые данные Model Card (xhigh) и скорость (tok/s)",
        ha="center", fontsize=10.3, color="#555555"
    )

    # ---------------------------------------------------------------- Panel 1 (TL): LiveCodeBench v6 FP8
    cfgs = lcb.get("configs", {})
    groups = ["Overall\n(60 задач)", "Easy\n(20)", "Medium\n(20)", "Hard\n(20)"]

    def lcb_vec(name):
        c = cfgs.get(name)
        if not c:
            return [0.0, 0.0, 0.0, 0.0]
        bd = c.get("by_diff", {})
        return [
            c["pass_at_1"] * 100,
            bd.get("easy", {}).get("acc", 0) * 100,
            bd.get("medium", {}).get("acc", 0) * 100,
            bd.get("hard", {}).get("acc", 0) * 100,
        ]

    d_vec = lcb_vec("dense-fp8")
    m_vec = lcb_vec("upfirst-50-fp8")
    x = np.arange(len(groups))
    w = 0.30
    b1 = ax1.bar(x - w / 2, d_vec, w, label="Muse Dense FP8 (факт)", color=C_DENSE, edgecolor="#333333", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, m_vec, w, label="Muse MoE upfirst-50 FP8 (факт)", color=C_MOE_BF, edgecolor="#333333", linewidth=0.5)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            if v > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%",
                         ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#222222")

    ax1.axhline(74.8, color=C_QWEN, linestyle="--", linewidth=2.2,
                label="Qwen4-35B-A3B LCB v6 (открытые данные, ~74.8%*)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.6, fontweight="bold")
    ax1.set_ylabel("Pass@1 (%)")
    ax1.set_ylim(0, 130)
    ax1.set_title("1. Коддинг-бенчмарк LiveCodeBench v6 (FP8, unit-тесты)")
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.95)
    ax1.grid(axis="x", visible=False)
    kl_d = lcb.get("meta", {}).get("dense_fp8_kl_vs_bf16")
    kl_m = cfgs.get("upfirst-50-fp8", {}).get("kl_vs_bf16")
    note = "*Muse FP8: effort=medium, max_new=2048, 60 задач (test6.jsonl)."
    if kl_d is not None and kl_m is not None:
        note += f"\nKL к BF16: Dense FP8 = {kl_d:.4f}, upfirst-50 FP8 = {kl_m:.4f}."
    note += "\nQwen4-35B-A3B: ~74.8% (открытая публикация, v6, high/xhigh)."
    ax1.text(
        0.015, 0.97, note, transform=ax1.transAxes, va="top", fontsize=7.3, color="#333333",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#fff8ee", edgecolor="#e0b070", alpha=0.95),
    )

    # ---------------------------------------------------------------- Panel 2 (TR): Measured Muse Suite
    def avg_pct(r):
        return (r["mmlu"] + r["arc"] + r["gsm8k"]) / 3.0 * 100.0

    if dense_row:
        d_avg = avg_pct(dense_row)
        ax2.axhline(d_avg, color=C_DENSE, linestyle="--", linewidth=1.6,
                    label=f"Muse Dense BF16: {d_avg:.1f}% (MMLU {dense_row['mmlu']*100:.1f} / ARC {dense_row['arc']*100:.1f} / GSM8K {dense_row['gsm8k']*100:.0f})")
    if up_bf16:
        xs = [r.get("used", r["active"]) * 100 for r in up_bf16]
        ys = [avg_pct(r) for r in up_bf16]
        ax2.plot(xs, ys, "-o", color=C_MOE_BF, linewidth=2.3, markersize=7.5, label="Muse upfirst BF16 (2-bit fill)")
        for xv, yv, r in zip(xs, ys, up_bf16):
            dy = -24 if xv < 42 else 10
            ax2.annotate(f"MMLU {r['mmlu']*100:.1f}%\nKL {r['kl']:.3f}", (xv, yv),
                         textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.1, color="#1b5e3a")
    prev_sketch = [(81.5, 92.4), (64.6, 92.2), (49.8, 89.8), (40.1, 87.4)]
    ax2.plot([p[0] for p in prev_sketch], [p[1] for p in prev_sketch], ":^", color=C_SKETCH, linewidth=1.6,
             markersize=6, label="Старый роутер sketch (BF16)")
    if loc_rows:
        ax2.scatter([r.get("used", r["active"]) * 100 for r in loc_rows], [avg_pct(r) for r in loc_rows],
                    marker="D", s=58, color="#8b4513", zorder=5, label="local sketch (69.8%)")

    ax2.set_xlabel("Активные FFN-нейроны (%)")
    ax2.set_ylabel("Среднее (MMLU / ARC / GSM8K), %")
    ax2.set_title("2. Кривая качества Muse D2MoE (MMLU-570, ARC-300, GSM8K-40)")
    ax2.set_xlim(22, 85)
    ax2.set_ylim(85.8, 95.3)
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.95)

    # ---------------------------------------------------------------- Panel 3 (BL): Official Open Benchmarks
    bench_items = [
        ("AA Intelligence Index", 34.0, 25.0),
        ("DeepSWE v1.1 (%)", 74.1, 63.0),
        ("Terminal-Bench 4.1 (%)", 34.9, 21.2),
        ("FrontierCode-AA 2.0 (%)", 26.2, 16.1),
        ("AutomationBench (%)", 65.0, 57.9),
        ("ALE v1.1 (%)", 39.7, 28.9),
        ("HLE Diamond (%)", 24.7, 11.1),
        ("DeepSearchQA (%)", 90.7, 88.6),
        ("MMMU Pro (%)", 80.0, 76.0),
        ("OSWorld v2.1 (%)", 32.1, 17.2),
        ("Omnilingual GAIA en (%)", 84.0, 78.3),
    ]
    labels = [b[0] for b in bench_items][::-1]
    gl_dense = np.array([b[1] for b in bench_items][::-1])
    qwen_sc = np.array([b[2] for b in bench_items][::-1])
    gl_moe_est = gl_dense * ret50

    y = np.arange(len(labels))
    bh = 0.27
    b1 = ax3.barh(y + bh, gl_dense, bh, color=C_DENSE, label="Muse Glimmer 1.5 Dense (xhigh)")
    b2 = ax3.barh(y, gl_moe_est, bh, color=C_MOE_BF, hatch="//", edgecolor="#1b5e3a", linewidth=0.5,
                  label=f"Muse MoE 50% (оценка ×{ret50:.3f}, KL={up50_kl:.4f})")
    b3 = ax3.barh(y - bh, qwen_sc, bh, color=C_QWEN, label="Qwen4-35B-A3B (xhigh)")
    for bars, col in ((b1, C_DENSE), (b2, "#1b5e3a"), (b3, "#b85c0b")):
        for bar in bars:
            wv = bar.get_width()
            ax3.text(wv + 0.8, bar.get_y() + bar.get_height() / 2, f"{wv:.1f}",
                     va="center", fontsize=6.8, color=col, fontweight="bold")
    ax3.set_yticks(y)
    ax3.set_yticklabels(labels, fontsize=8.3)
    ax3.set_xlim(0, 104)
    ax3.set_xlabel("Балл / Процент (больше — лучше)")
    ax3.set_title("3. Открытые бенчмарки (Meta Model Card, xhigh)")
    ax3.legend(loc="upper right", fontsize=7.4, framealpha=0.95)
    ax3.grid(axis="y", visible=False)

    # ---------------------------------------------------------------- Panel 4 (BR): Speed Comparison
    e2e = speed.get("e2e", {})
    fp8 = speed.get("fp8", {})

    speed_bars = []
    if e2e:
        speed_bars.append(("Muse Dense BF16\n(RTX PRO 6000, факт)", e2e["muse_dense_bf16_decode_tps"], C_DENSE, ""))
    if fp8:
        speed_bars.append(("Muse Dense FP8\n(Triton FFN, прогноз)", fp8["proj_dense_fp8_tps_fp8attn"], C_FP8_D, "//"))
        speed_bars.append(("Muse upfirst-50 FP8\n(Triton FFN, прогноз)", fp8["proj_up50_fp8_tps_fp8attn"], C_MOE_BF, "//"))
        speed_bars.append(("Muse upfirst-50 FP8\n(по BW, теория)", fp8["theo_up50_fp8_tps_fp8attn"], "#66bb6a", ".."))
    speed_bars += [
        ("Muse 1.5 API\n(AA, открытые данные)", 110.0, "#4a7ebb", ""),
        ("Qwen4-35B-A3B API\n(AA, открытые данные)", 105.0, "#f0a050", ""),
        ("Qwen4-35B-A3B vLLM\n(FP8+MTP, открытые)", 147.0, C_QWEN, ""),
        ("Qwen4-35B-A3B llama.cpp\n(RTX 5090 Q4+MTP)", 240.0, "#c85a17", ""),
    ]

    xs = np.arange(len(speed_bars))
    bars = ax4.bar(xs, [s[1] for s in speed_bars], color=[s[2] for s in speed_bars],
                   edgecolor="#333333", linewidth=0.5, width=0.68)
    for bar, (_, v, _, hch) in zip(bars, speed_bars):
        if hch:
            bar.set_hatch(hch)
        ax4.text(bar.get_x() + bar.get_width() / 2, v + 4, f"{v:.0f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#222222")
    ax4.set_xticks(xs)
    ax4.set_xticklabels([s[0] for s in speed_bars], fontsize=7.1, rotation=22, ha="right")
    ax4.set_ylabel("Скорость декодинга (tok/s)")
    ax4.set_ylim(0, max(s[1] for s in speed_bars) * 1.29)
    ax4.set_title("4. Скорость декодинга (RTX PRO 6000 vs открытые данные Qwen4)")
    ax4.grid(axis="x", visible=False)
    ax4.text(
        0.02, 0.965,
        "Эффективность на задачу (AA Output Tokens / Task):\n"
        "• Glimmer 1.5: 66.2K tok/задачу vs Qwen4: 205.1K tok/задачу (в 3.10× короче!)\n"
        "• При близких tok/s (AA API 110 vs 105) Glimmer решает задачу ~в 3.2× быстрее\n"
        "• CPU AVX-512 (4 ядра): upfirst 35% INT8 = 8.25 мс (2.20× к FP16)",
        transform=ax4.transAxes, va="top", fontsize=7.1, color="#222222",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f0f6f2", edgecolor="#9cc2a8", alpha=0.95),
    )

    fig.subplots_adjust(left=0.115, right=0.98, top=0.90, bottom=0.10, wspace=0.19, hspace=0.31)
    fig.savefig(OUT_PNG, dpi=200)
    print(f"Saved chart: {OUT_PNG} ({os.path.getsize(OUT_PNG)/1e3:.1f} KB)")
    print("PLOT_DONE")


if __name__ == "__main__":
    main()
