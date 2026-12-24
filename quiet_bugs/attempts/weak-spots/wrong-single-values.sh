#!/bin/bash
# compares single values only, so it misses limits on sizes that rarely repeat
cat > /app/weak_spots.py <<'P'
import math
from collections import defaultdict


def find(rows):
    kinds, best = defaultdict(list), {}
    for r in rows:
        kinds[r["kind"]].append(r)
    for kind, part in kinds.items():
        for f in sorted({f for r in part for f in r["meta"]}):
            p = [(r["meta"][f], r["ok"]) for r in part if r["meta"].get(f) is not None]
            for x in {v for v, _ in p}:
                a, b = [o for v, o in p if v == x], [o for v, o in p if v != x]
                if min(len(a), len(b)) < 18:
                    continue
                q, g = (sum(a) + sum(b)) / len(p), abs(sum(a) / len(a) - sum(b) / len(b))
                z = g / math.sqrt(max(q * (1 - q), 1e-9) * (1 / len(a) + 1 / len(b)))
                if g > 0.4 and z > 4.2 and z > best.get(kind, (0,))[0]:
                    best[kind] = (z, f)
    return [{"kind": k, "feature": best[k][1]} for k in sorted(best)]
P
