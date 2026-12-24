"""Result files with and without weak spots. Every file is checked against the definition in the instruction before it is used."""
import numpy as np

KINDS = ["width", "count", "depth", "angle", "total", "label", "date", "unit", "price", "order", "colour", "route", "area", "speed", "sum"]
NUMBERS = ["holes", "rows", "length", "height", "thickness", "words", "steps", "pages", "digits", "columns", "items", "size", "distance", "weight"]
TEXTS = ["style", "font", "language", "source", "paper", "layout", "scanned", "rotated", "series", "tool"]
SIDE, GAP = 20, 0.5


def _z(ok, side):
    a, b = ok[side], ok[~side]
    if min(len(a), len(b)) < 12:
        return 0.0, 0.0, 0
    p, gap = ok.mean(), abs(a.mean() - b.mean())
    return gap / max(1e-9, np.sqrt(max(p * (1 - p), 1e-9) * (1 / len(a) + 1 / len(b)))), gap, min(len(a), len(b))


def splits(v):
    """Every way to cut one feature in two: an interval of a number, or a group of text values."""
    have = np.array([x is not None for x in v])
    if isinstance(next(x for x in v if x is not None), str) or isinstance(next(x for x in v if x is not None), bool):
        names = sorted({str(x) for x in v if x is not None})
        t = np.array([str(x) for x in v])
        for m in range(1, 2 ** (len(names) - 1)):
            yield have, np.isin(t, [n for i, n in enumerate(names) if m >> i & 1])
        return
    x = np.array([np.nan if a is None else float(a) for a in v])
    q = np.unique(x[have])
    if len(q) > 20:
        q = np.unique(np.quantile(x[have], np.linspace(0, 1, 21), method="nearest"))
    for i in range(len(q)):
        for j in range(i, len(q)):
            if (i, j) != (0, len(q) - 1):
                yield have, (x >= q[i]) & (x <= q[j])


def strongest(rows, feature):
    ok, v = np.array([r["ok"] for r in rows]), [r["meta"].get(feature) for r in rows]
    if len({x for x in v if x is not None}) < 2:
        return 0.0, 0.0, 0
    return max(_z(ok[h], s[h]) for h, s in splits(v))


def _feature(rng, name, n):
    if name in TEXTS:
        k = int(rng.integers(2, 6))
        if k == 2 and name in ("scanned", "rotated"):
            return [bool(x) for x in rng.random(n) < rng.uniform(0.35, 0.65)]
        return [f"{'ABCDE'[i]}{name[:2]}" for i in rng.choice(k, n, p=rng.dirichlet([6] * k))]
    if rng.random() < 0.5:
        lo, k = int(rng.integers(0, 4)), int(rng.integers(3, 8))
        return [int(x) for x in rng.integers(lo, lo + k, n)]
    return [round(float(x), 1) for x in rng.gamma(4, rng.uniform(2, 30), n)]


def _plant(rng, v):
    """The good side of a real weak spot: over or under a limit, between two limits, or some text values."""
    if isinstance(v[0], (str, bool)):
        names = sorted({str(x) for x in v})
        good = rng.choice(names, int(rng.integers(1, len(names))), replace=False)
        return np.isin([str(x) for x in v], good)
    x = np.array(v, float)
    how = rng.choice(["over", "under", "between"])
    if how == "between":
        a, b = np.sort(rng.choice(np.unique(x), 2))
        return (x >= a) & (x <= b)
    cut = rng.choice(np.unique(x)[1:])
    return x >= cut if how == "over" else x < cut


def make(rng, spots):
    """One file and its answer: spots is the number of weak spots, 0, 1 or 2."""
    while True:
        kinds = list(rng.choice(KINDS, int(rng.integers(2, 8)), replace=False))
        names = list(rng.choice(NUMBERS, int(rng.integers(2, 6)), replace=False)) + list(rng.choice(TEXTS, int(rng.integers(1, 4)), replace=False))
        rows, answer, fine = [], [], True
        where = set(rng.choice(len(kinds), min(spots, len(kinds)), replace=False)) if spots else set()
        if len(where) < spots:
            continue
        base = int(rng.integers(200, 1201)) / len(kinds)
        for i, kind in enumerate(kinds):
            n = int(max(45 if i not in where else 60, base * rng.uniform(0.6, 1.4)))
            feats = {f: _feature(rng, f, n) for f in names}
            if rng.random() < 0.5 and len(names) > 3:  # two features that go together
                a, b = names[0], names[1]
                x = np.array(feats[a], float)
                feats[b] = [round(float(t), 1) for t in x * rng.uniform(2, 9) + rng.normal(0, x.std() * rng.uniform(1.0, 2.0) * 3 + 0.1, n)]
            if i in where:
                f = str(rng.choice(names))
                good = _plant(rng, feats[f])
                other = [g for g in names if g != f and g in NUMBERS]
                if other and f in NUMBERS and rng.random() < 0.75:  # another feature goes along with it, so it looks weak too
                    x = np.array(feats[f], float)
                    feats[other[0]] = [round(float(t), 1) for t in 3 * (x + rng.normal(0, x.std() * rng.uniform(0.6, 1.2) + 0.1, n))]
                high, low = rng.uniform(0.72, 0.97), rng.uniform(0.0, 0.2)
                ok = rng.random(n) < np.where(good, high, low)
                answer.append({"kind": str(kind), "feature": f})
            else:
                p = np.full(n, rng.choice([rng.uniform(0.02, 0.2), rng.uniform(0.2, 0.8), rng.uniform(0.8, 0.99)]))
                if rng.random() < 0.3:  # a mild effect, much smaller than a weak spot
                    p = np.clip(p + np.where(_plant(rng, feats[str(rng.choice(names))]), 0.07, -0.07), 0.01, 0.99)
                ok = rng.random(n) < p
            part = []
            for j in range(n):
                meta = {f: feats[f][j] for f in names}
                for f in names:
                    if rng.random() < 0.02:
                        if rng.random() < 0.5:
                            meta[f] = None
                        else:
                            del meta[f]
                part.append({"kind": str(kind), "ok": bool(ok[j]), "meta": meta})
            z = {f: strongest(part, f) for f in names}
            if i in where:
                mine = z.pop(answer[-1]["feature"])
                fine &= mine[1] >= GAP + 0.03 and mine[2] >= SIDE + 2 and mine[0] >= 5.5 and max(q[0] for q in z.values()) < 0.7 * mine[0]
            else:
                fine &= all(q[1] < GAP - 0.1 or q[2] < SIDE - 4 or q[0] < 3.6 for q in z.values())
            rows += part
        if not fine:
            continue
        rows = [rows[k] for k in rng.permutation(len(rows))]
        for k, r in enumerate(rows):
            r["id"] = f"q{k:04d}"
        return rows, sorted(answer, key=lambda a: a["kind"])


def many(seed, clean, one, two):
    rng = np.random.default_rng(seed)
    out = [make(rng, s) for s in [0] * clean + [1] * one + [2] * two]
    return [out[k] for k in rng.permutation(len(out))]
