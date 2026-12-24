"""The results of version 3 from the saved scores, with the tests set beforehand. Builds nothing and runs no model-written code.   python table.py"""
import json
from collections import defaultdict
from pathlib import Path

from report4 import FIVE, flips, mcnemar, wilson

H = Path(__file__).resolve().parent / "results"
S = {n: [json.loads(x) for x in open(H / f"scores_{n}.jsonl")] for n in ("r3_test4", "r2_test4", "r3_set2b", "r2_set2b", "r3_hub", "r2_hub", "r3_real1", "v2_set2", "r3_test4_checked", "r3_set2b_checked")}
for n, rows in S.items():
    by = defaultdict(list)
    for r in rows:
        by["all"].append(r)
        by[r["family"]].append(r)
    print(n)
    for f, v in by.items():
        k = sum(r["exact"] for r in v)
        print(f"  {f:10s} exact {k:3d} of {len(v):3d} ({wilson(k, len(v))})  detail {sum(r['detail'] for r in v) / len(v):.1%}")
ex = lambda n, fam=None: {r["id"]: r["exact"] for r in S[n] if fam is None or r["family"] in fam}
a, b = ex("r3_test4", FIVE), ex("r2_test4", FIVE)
print("H1", sum(a.values()), "against", sum(b.values()), "of", len(a), "p = %.2g" % mcnemar(a, b)[2])
print("H2", sum(ex("r3_set2b").values()), "against", sum(ex("v2_set2").values()), "of 120, at least", sum(ex("v2_set2").values()) - 6, "needed")
a, b = ({r["id"]: r["detail"] for r in S[n] if r["family"] == "ubracket"} for n in ("r3_test4", "r2_test4"))
print("H3 detail %.1f%% against %.1f%%" % (100 * sum(a.values()) / 40, 100 * sum(b.values()) / 40), "p = %.2g" % flips([a[i] - b[i] for i in a]))
a, b = ex("r3_hub"), ex("r2_hub")
print("H4", sum(a.values()), "against", sum(b.values()), "of", len(a), "p = %.2g" % mcnemar(a, b)[2])
a = {("t", i): v for i, v in ex("r3_test4_checked", FIVE).items()} | {("s", i): v for i, v in ex("r3_set2b_checked").items()}
b = {("t", i): v for i, v in ex("r3_test4", FIVE).items()} | {("s", i): v for i, v in ex("r3_set2b").items()}
x, y, p = mcnemar(a, b)
print("H5", sum(a.values()), "against", sum(b.values()), "of", len(a), f"only one right {x} / {y}, p = {p:.2g}")
