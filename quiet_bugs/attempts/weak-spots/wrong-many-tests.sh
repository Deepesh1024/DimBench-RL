#!/bin/bash
# calls every split with p below 0.05 a weak spot, without counting how many it tried
cat > /app/weak_spots.py <<'P'
from collections import defaultdict


def sides(vals):
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        lv = sorted(set(vals))
        if len(lv) > 20:
            s = sorted(vals); lv = sorted({s[int(i * (len(s) - 1) / 20)] for i in range(21)})
        return [(lambda v, a=a, b=b: a <= v <= b) for a in lv for b in lv if a <= b]
    return [(lambda v, x=x: v == x) for x in sorted(set(vals), key=str)]


def tables(rows):
    kinds = defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r)
    for kind in sorted(kinds):
        for f in sorted({f for r in kinds[kind] for f in r["meta"]}):
            p = [(r["meta"][f], r["ok"]) for r in kinds[kind] if r["meta"].get(f) is not None]
            for s in sides([v for v, _ in p]) if p else []:
                a, b = [o for v, o in p if s(v)], [o for v, o in p if not s(v)]
                if a and b:
                    yield kind, f, a, b

import math


def find(rows):
    best = {}
    for kind, f, a, b in tables(rows):
        n, m = len(a), len(b)
        p = (sum(a) + sum(b)) / (n + m)
        z = abs(sum(a) / n - sum(b) / m) / math.sqrt(max(p * (1 - p), 1e-9) * (1 / n + 1 / m))
        if z > 1.96 and z > best.get(kind, (0,))[0]:
            best[kind] = (z, f)
    return [{"kind": k, "feature": best[k][1]} for k in sorted(best)]
P
