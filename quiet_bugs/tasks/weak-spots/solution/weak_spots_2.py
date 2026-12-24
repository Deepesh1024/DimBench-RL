"""The same job with exact tests instead of shuffles: Fisher's test for every split, with the limit divided by the number of splits tried."""
import math
from collections import defaultdict
from functools import lru_cache
from itertools import combinations

LOG = [0.0]
for i in range(1, 5000):
    LOG.append(LOG[-1] + math.log(i))


def _choose(n, k):
    return LOG[n] - LOG[k] - LOG[n - k]


@lru_cache(maxsize=200_000)
def _fisher(a, m, t, n):
    """Chance of a table at least as unlikely: a right answers among m questions, t right answers among all n."""
    lo, hi, base = max(0, t - (n - m)), min(m, t), _choose(n, t)
    p = [math.exp(_choose(m, k) + _choose(n - m, t - k) - base) for k in range(lo, hi + 1)]
    return min(1.0, sum(x for x in p if x <= p[a - lo] * (1 + 1e-9)))


def _sides(values):
    """The groups of values that could be one side of a weak spot."""
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        levels = sorted(set(values))
        if len(levels) > 16:
            s = sorted(values)
            levels = sorted({s[round(i * (len(s) - 1) / 16)] for i in range(17)})
        edges = [(a, b) for a in levels for b in levels if a <= b and (a, b) != (levels[0], levels[-1])]
        return [lambda v, a=a, b=b: a <= v <= b for a, b in edges]
    names = sorted({str(v) for v in values})
    return [lambda v, g=g: str(v) in g for k in range(1, len(names) // 2 + 1) for g in combinations(names, k)]


def find(rows):
    kinds = defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r)
    out = []
    for kind in sorted(kinds):
        part, tried, best = kinds[kind], 0, (1.0, 0.0, None)
        for name in sorted({f for r in part for f in r["meta"]}):
            pairs = [(r["meta"][name], bool(r["ok"])) for r in part if r["meta"].get(name) is not None]
            if len({str(v) for v, _ in pairs}) < 2:
                continue
            n, t = len(pairs), sum(o for _, o in pairs)
            for inside in _sides([v for v, _ in pairs]):
                got = [o for v, o in pairs if inside(v)]
                m, a = len(got), sum(got)
                if m < 18 or n - m < 18:
                    continue
                tried += 1
                gap = abs(a / m - (t - a) / (n - m))
                if gap >= 0.4:
                    best = min(best, (_fisher(a, m, t, n), -gap, name))
        if best[2] and best[0] * tried * len(kinds) < 0.02:
            out.append({"kind": kind, "feature": best[2]})
    return out
