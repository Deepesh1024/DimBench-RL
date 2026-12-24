#!/bin/bash
# reports the biggest gap per kind if it is over 0.5, however small the group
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

def find(rows):
    best = {}
    for kind, f, a, b in tables(rows):
        g = abs(sum(a) / len(a) - sum(b) / len(b))
        if g >= 0.5 and g > best.get(kind, (0,))[0]:
            best[kind] = (g, f)
    return [{"kind": k, "feature": best[k][1]} for k in sorted(best)]
P
