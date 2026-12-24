"""Finds features that split one kind of question into a part the model can do and a part it cannot.

For each kind, the best split over all features gets one score. Shuffling the right and wrong answers of that kind shows how high the best split
gets by chance, so trying many splits is paid for. Several kinds are tested, so the limit is divided by their number.
"""
import numpy as np

MIN_SIDE, MIN_GAP, ALPHA, SHUFFLES = 12, 0.35, 0.002, 1500


def _values(rows, name):
    v = [r["meta"].get(name) for r in rows]
    seen = [x for x in v if x is not None]
    number = bool(seen) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in seen)
    return [None if x is None else float(x) if number else str(x) for x in v], number


def _best(cum, tot, n_cum, n, intervals):
    """Highest score of a split into an interval of groups and the rest. cum: right answers up to each group, one row per shuffle."""
    best = np.zeros(cum.shape[0])
    gap = np.zeros(cum.shape[0])
    g = len(n_cum) - 1
    pairs = [(a, b) for a in range(g) for b in range(a + 1, g + 1) if (a, b) != (0, g) and (intervals or a == 0)]
    if not pairs:
        return best, gap
    a, b = np.array(pairs).T
    m = n_cum[b] - n_cum[a]
    keep = (m >= MIN_SIDE) & (n - m >= MIN_SIDE)
    if not keep.any():
        return best, gap
    a, b, m = a[keep], b[keep], m[keep]
    for s in range(0, len(a), 4000):
        aa, bb, mm = a[s:s + 4000], b[s:s + 4000], m[s:s + 4000]
        k = cum[:, bb] - cum[:, aa]
        d = k / mm - (tot - k) / (n - mm)
        p = tot / n
        z = np.abs(d) / np.sqrt(max(p * (1 - p), 1e-9) * (1 / mm + 1 / (n - mm)))
        j = z.argmax(1)
        zz, dd = z[np.arange(len(z)), j], np.abs(d[np.arange(len(z)), j])
        up = zz > best
        best[up], gap[up] = zz[up], dd[up]
    return best, gap


def _score(ok, values, number):
    """ok: one row per shuffle, the first is the real one. Returns the best score and gap of each row."""
    have = np.array([v is not None for v in values])
    n = int(have.sum())
    if n < 2 * MIN_SIDE:
        return None
    vals = [v for v in values if v is not None]
    levels = sorted(set(vals))
    if len(levels) < 2:
        return None
    if number and len(levels) > 24:  # many different numbers: 24 bins with the same number of questions
        cut = np.unique(np.quantile(vals, np.linspace(0, 1, 25)[1:-1]))
        idx = np.searchsorted(cut, vals, side="left")
        g = len(cut) + 1
    else:
        pos = {v: i for i, v in enumerate(levels)}
        idx, g = np.array([pos[v] for v in vals]), len(levels)
    y = ok[:, have].astype(float)
    right = np.stack([y[:, idx == i].sum(1) for i in range(g)], 1)
    size = np.bincount(idx, minlength=g).astype(float)
    tot = float(y[0].sum())
    if number:
        cum = np.concatenate([np.zeros((len(y), 1)), right.cumsum(1)], 1)
        return _tot_best(cum, y, np.concatenate([[0], size.cumsum()]), n, True)
    order = np.argsort(-right / np.maximum(size, 1), axis=1, kind="stable")  # best values first, separately in each shuffle
    out_z, out_d = np.zeros(len(y)), np.zeros(len(y))
    r, s = np.take_along_axis(right, order, 1).cumsum(1), size[order].cumsum(1)
    for k in range(g - 1):
        m, a = s[:, k], r[:, k]
        good = (m >= MIN_SIDE) & (n - m >= MIN_SIDE)
        t = y.sum(1)
        with np.errstate(all="ignore"):
            d = a / m - (t - a) / (n - m)
            p = t / n
            z = np.abs(d) / np.sqrt(np.maximum(p * (1 - p), 1e-9) * (1 / m + 1 / (n - m)))
        up = good & (z > out_z)
        out_z[up], out_d[up] = z[up], np.abs(d[up])
    return out_z, out_d


def _tot_best(cum, y, n_cum, n, intervals):
    """Shuffles can move right answers to questions without a value, so the total differs per row; group rows by total."""
    t = y.sum(1)
    z, d = np.zeros(len(y)), np.zeros(len(y))
    for v in np.unique(t):
        rows = np.flatnonzero(t == v)
        z[rows], d[rows] = _best(cum[rows], float(v), n_cum, n, intervals)
    return z, d


def find(rows):
    kinds = {}
    for r in rows:
        kinds.setdefault(r["kind"], []).append(r)
    kinds = {k: v for k, v in kinds.items() if len(v) >= 2 * MIN_SIDE}
    out = []
    for kind, part in sorted(kinds.items()):
        ok = np.array([bool(r["ok"]) for r in part])
        if ok.sum() < 8 or (~ok).sum() < 8:
            continue
        rng = np.random.default_rng(0)
        shuffled = np.stack([ok] + [rng.permutation(ok) for _ in range(SHUFFLES)])
        names = sorted({n for r in part for n in r["meta"]})
        top, real = np.zeros(len(shuffled)), []
        for name in names:
            res = _score(shuffled, *_values(part, name))
            if res is None:
                continue
            z, d = res
            top = np.maximum(top, z)
            real.append((z[0], d[0], name))
        if not real:
            continue
        z, gap, name = max(real)
        p = (1 + (top[1:] >= z - 1e-12).sum()) / (1 + SHUFFLES)
        if p <= ALPHA and gap >= MIN_GAP:
            out.append({"kind": kind, "feature": name})
    return out
