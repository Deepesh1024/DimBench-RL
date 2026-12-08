"""Markdown table from an eval_vllm.py results.jsonl (latest row per name and split wins).

  python summarize.py --dir results_v2   ->  prints and writes <dir>/summary.md
"""
import argparse, json, os

a = argparse.ArgumentParser()
a.add_argument("--dir", default="results_v2")
c = a.parse_args()
rows = {}
for l in open(os.path.join(c.dir, "results.jsonl")):
    r = json.loads(l)
    rows[(r["name"], r["split"])] = r
names = list(dict.fromkeys(n for n, _ in rows))
splits = list(dict.fromkeys(s for _, s in rows))
groups = sorted({g for r in rows.values() for g in r["by_group"]})
out = []
for s in splits:
    out += [f"\n## split: {s}\n",
            "| model | tokens | exact [95% CI] | mean score | answered | hit token limit | mean tokens | " + " | ".join(groups) + " |",
            "|---" * (7 + len(groups)) + "|"]
    for n in names:
        r = rows.get((n, s))
        if r:
            ms = f"{r['mean_score']:.1%}" if "mean_score" in r else "-"
            out.append(f"| {n} | {r['max_new']} | {r['accuracy']:.1%} {r['ci95']} | {ms} | {r['answered']:.0%} | {r['truncated']:.0%} | "
                       f"{r['mean_tokens']:.0f} | " + " | ".join(f"{r['by_group'].get(g, float('nan')):.0%}" for g in groups) + " |")
text = "\n".join(out) + "\n"
open(os.path.join(c.dir, "summary.md"), "w").write(text)
print(text)
