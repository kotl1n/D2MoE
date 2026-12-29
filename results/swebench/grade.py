"""Grade evallogs with the SWE-bench harness (swebench==4.1.0 reads the public dataset rows)."""
import collections, json, sys
from pathlib import Path
from swebench.harness.grading import get_eval_report
from swebench.harness.test_spec.test_spec import make_test_spec

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent)
MODES = ("gold", "dense", "experts", "neurons", "bayes60", "bayes45")
res = collections.defaultdict(dict)
for inst in json.load(open(D / "swe_instances.json")):
    spec = make_test_spec(inst)
    iid = inst["instance_id"]
    for m in MODES:
        log = D / "evallogs" / m / f"{iid}.log"
        if log.exists():
            r = get_eval_report(spec, {"instance_id": iid, "model_name_or_path": m, "model_patch": "x"}, str(log), False)[iid]
            res[m][iid] = bool(r["resolved"])
gold_ok = {i for i, x in res["gold"].items() if x}
for m in MODES:
    v = res[m]
    if v:
        sub = [i for i in v if i in gold_ok]
        print(f"{m:8s} resolved {sum(v.values()):2d} / graded {len(v):2d} | where the reference patch passes: {sum(v[i] for i in sub)}/{len(sub)}")
json.dump(res, open(D / "swe_results.json", "w"), indent=1)
