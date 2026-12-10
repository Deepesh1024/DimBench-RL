"""Checks registered for the real drawing sets (PREREG_RFQ.md, addendum of 10 Dec 2026), from saved outputs.

  python real_checks.py --dir results_oshw2 --split oshw2
  python real_checks.py --dir results_oshw2 --split oshw2 --relabel   # score against the current labels.json

Without --relabel, every row is scored against the answer key stored in it at run time. With --relabel, the answer
and ignored fields come from real/<split>/labels.json, so label corrections made after the run can be reported
next to the original result. No model is run.
"""
import argparse
import collections
import json
import os
import re

from compare import sign_flip
from scoring import item_score

a = argparse.ArgumentParser()
a.add_argument("--dir", required=True)
a.add_argument("--split", required=True)
a.add_argument("--a", default="grpo4b_rfq2_tok512", help="the model the others are compared with")
a.add_argument("--relabel", action="store_true")
c = a.parse_args()

lab = json.load(open(os.path.join("real", c.split, "labels.json")))
project = {s: v["project"] for s, v in lab["sources"].items()}
names = list(dict.fromkeys(json.loads(l)["name"] for l in open(os.path.join(c.dir, "results.jsonl"))))
rows = {}
for n in names:
    rows[n] = [json.loads(l) for l in open(os.path.join(c.dir, f"outputs_{n}_{c.split}.jsonl"))]
    for r in rows[n]:
        if c.relabel:
            v = lab["sheets"][r["sheet"]][r["kind"]]
            r["answer"], r["ignore"] = json.dumps(v["answer"], ensure_ascii=False), v.get("ignore", [])
        r["score"] = item_score(r["text"], r)


def parsed(t):
    m = re.search(r"<answer>(.*?)</answer>", t, re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except ValueError:
        return None


def mean(x):
    return 100 * sum(x) / len(x)


print(f"## {c.split}{' (current labels)' if c.relabel else ''}\n")
print("| model | mean score | " + " | ".join(sorted({r['kind'] for r in rows[names[0]]})) + " | invented title values "
      "| null for a filled field | projection answered `first` | hole groups right | callout strings, answer / key |")
print("|---" * (len({r["kind"] for r in rows[names[0]]}) + 7) + "|")
for n in names:
    by = collections.defaultdict(list)
    inv = nul = n_null = n_val = first = n_proj = 0
    groups = [0, 0]; listed = [0, 0]
    for r in rows[n]:
        by[r["kind"]].append(r["score"])
        key, p = json.loads(r["answer"]), parsed(r["text"])
        if r["kind"] == "read_title":
            p = p if isinstance(p, dict) else {}
            n_proj += 1; first += p.get("projection") == "first"
            for f, v in key.items():
                if f in r["ignore"]:
                    continue
                empty = p.get(f) in (None, "", "null")
                if v is None:
                    n_null += 1; inv += not empty
                else:
                    n_val += 1; nul += empty
        elif r["kind"] == "extract_holes":
            groups[1] += 1; groups[0] += isinstance(p, list) and len(p) == len(key)
        elif r["kind"] == "read_callouts":
            listed[0] += len(p) if isinstance(p, list) else 0; listed[1] += len(key)
    kinds = " | ".join(f"{mean(by[k]):.1f}%" for k in sorted(by))
    print(f"| {n} | {mean([r['score'] for r in rows[n]]):.1f}% | {kinds} | {inv}/{n_null} | {nul}/{n_val} "
          f"| {first}/{n_proj} | {groups[0]}/{groups[1]} | {listed[0]}/{listed[1]} |")

print(f"\n### {c.a} against each model\n")
print("| other model | per item: diff, p | per sheet: diff, p, sheets ahead / behind | per project (sheet-mean diff) |")
print("|---|---|---|---|")
A = rows[c.a]
for n in names:
    if n == c.a:
        continue
    B = rows[n]
    assert all(x["sheet"] == y["sheet"] and x["kind"] == y["kind"] for x, y in zip(A, B))
    d = [x["score"] - y["score"] for x, y in zip(A, B)]
    sheet = collections.defaultdict(list)
    for x, v in zip(A, d):
        sheet[x["sheet"]].append(v)
    ds = {s: sum(v) / len(v) for s, v in sheet.items()}
    proj = collections.defaultdict(list)
    for s, v in ds.items():
        proj[project[s]].append(v)
    pr = "; ".join(f"{k.split(' ')[0]} {mean(v):+.1f} ({len(v)})" for k, v in proj.items())
    print(f"| {n} | {mean(d):+.1f}, p = {sign_flip(d):.2g} | {mean(list(ds.values())):+.1f}, "
          f"p = {sign_flip(list(ds.values())):.2g}, {sum(v > 0 for v in ds.values())} / {sum(v < 0 for v in ds.values())} "
          f"| {pr} |")
