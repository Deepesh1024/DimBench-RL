"""Re-score saved eval_vllm.py outputs with the current scoring.py, without re-running any model.

  python rescore.py --dir results_rfq   ->  rewrites outputs_*.jsonl, results.jsonl and summary.md in place

Use it after a scorer fix. Rows keep every field; score, ok and answered are recomputed, and so are each run's
accuracy, CI, mean score and per-kind scores in results.jsonl.
"""
import argparse
import collections
import json
import os
import subprocess
import sys

from scoring import answered, item_score, wilson

a = argparse.ArgumentParser()
a.add_argument("--dir", default="results_rfq")
c = a.parse_args()

runs = {}
for l in open(os.path.join(c.dir, "results.jsonl")):
    r = json.loads(l)
    runs[(r["name"], r["split"])] = r

out = []
for (name, split), run in runs.items():
    path = os.path.join(c.dir, f"outputs_{name}_{split}.jsonl")
    rows = [json.loads(l) for l in open(path)]
    by_kind, by_group = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        r["score"] = round(item_score(r["text"], r), 4)
        r["ok"] = r["score"] >= 0.999
        r["answered"] = answered(r["text"], r)
        by_kind[r["kind"]].append(r["score"])
        by_group[r.get("group", r["kind"])].append(r["score"])
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    k = sum(r["ok"] for r in rows)
    old = run.get("mean_score")
    run.update(accuracy=round(k / len(rows), 3), ci95=wilson(k, len(rows)),
               mean_score=round(sum(r["score"] for r in rows) / len(rows), 3),
               answered=round(sum(r["answered"] for r in rows) / len(rows), 3),
               by_group={g: round(sum(v) / len(v), 3) for g, v in sorted(by_group.items())},
               by_kind={g: round(sum(v) / len(v), 3) for g, v in sorted(by_kind.items())})
    print(f"{name:20s} {split:5s} mean score {old} -> {run['mean_score']}")
    out.append(run)

with open(os.path.join(c.dir, "results.jsonl"), "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in out)
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "summarize.py"),
                "--dir", c.dir], check=True)
