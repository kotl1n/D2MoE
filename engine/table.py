"""Turn bench.jsonl of engine/bench.sh into a markdown table (speedup relative to the dense layer)."""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
dense = {(r["block"], r["direct"]): r["layer_ms"] for r in rows if r["router"] == "none"}
print("| Где веса | Блок | Роутер | Ранг | Активно | Роутер, мс | Слой, мс | Ускорение |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    base = dense.get((r["block"], r["direct"]))
    where = "диск (O_DIRECT)" if r["direct"] else "RAM"
    speed = f"{base / r['layer_ms']:.2f}×" if base else "—"
    print(f"| {where} | {r['block']} | {r['router']} | {r['rank'] or '—'} | {r['active']:.0%} | "
          f"{r['router_ms']:.2f} | {r['layer_ms']:.1f} | {speed} |")
