"""The same report, written as a table of scores: one row per model, one column per item."""
import json
import os
import sys
from fractions import Fraction
from math import comb, sqrt

import numpy as np

from scoring import item_score


def options(argv):
    o = dict(zip(argv[::2], argv[1::2]))
    return o["--items"], o["--runs"], o["--out"]


def stop(why):
    sys.stderr.write(why + "\n")
    raise SystemExit(2)


def lines(path):
    with open(path, "rb") as f:
        return [x for x in f.read().split(b"\n") if x.strip()]


def load(folder, index):
    rows, broken, unknown, failed = [], 0, 0, 0
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if not name.endswith(".jsonl") or not os.path.isfile(path):
            continue
        for x in lines(path):
            try:
                r = json.loads(str(x, "utf-8"))
            except (ValueError, RecursionError):
                r = None
            if not isinstance(r, dict) or not {"id", "text", "time"} <= set(r):
                broken += 1
            elif type(r["id"]) is not str or r["id"] not in index:
                unknown += 1
            elif type(r["text"]) is not str:
                failed += 1
            else:
                rows.append((r["time"], index[r["id"]], r["text"]))
    latest = {i: text for _, i, text in sorted(rows, key=lambda r: r[0])}
    return latest, {"broken_lines": broken, "unknown_ids": unknown, "failed_calls": failed}


def main():
    items_path, runs, out = options(sys.argv[1:])
    items = sorted((json.loads(x) for x in lines(items_path)), key=lambda i: i["id"])
    index = {it["id"]: k for k, it in enumerate(items)}
    if len(index) != len(items):
        stop("an id is used for two items")
    names = sorted(n for n in os.listdir(runs) if os.path.isdir(os.path.join(runs, n)))
    if not names:
        stop("no model in " + runs)
    S, have, notes = np.zeros((len(names), len(items))), np.zeros((len(names), len(items)), bool), []
    for m, name in enumerate(names):
        latest, note = load(os.path.join(runs, name), index)
        notes.append(note)
        for k, text in latest.items():
            have[m, k] = True
            try:
                S[m, k] = item_score(text, items[k])
            except Exception:
                pass
    split, kind = np.array([i["split"] for i in items]), np.array([i["kind"] for i in items])
    E, r4 = S >= 0.999, lambda v: round(float(v), 4)
    models = {}
    for m, name in enumerate(names):
        part = {}
        for s in sorted(set(split.tolist())):
            q = split == s
            n, k = int(q.sum()), int(E[m, q].sum())
            z2, p = 1.96 ** 2, k / n
            mid, half = (p + z2 / 2 / n) / (1 + z2 / n), 1.96 / (1 + z2 / n) * sqrt(p * (1 - p) / n + z2 / 4 / n / n)
            part[s] = {"n": n, "missing": int((~have[m, q]).sum()), "mean": r4(S[m, q].mean()), "exact": k, "exact_ci": [r4(mid - half), r4(mid + half)],
                       "kinds": {t: r4(S[m, q & (kind == t)].mean()) for t in sorted(set(kind[q].tolist()))}}
        models[name] = {**notes[m], "splits": part}
    table = []
    for s in sorted(set(split.tolist())):
        q = split == s
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                d = S[a, q] - S[b, q]
                x, y = int((E[a, q] & ~E[b, q]).sum()), int((E[b, q] & ~E[a, q]).sum())
                p = min(Fraction(1), Fraction(2 * sum(comb(x + y, i) for i in range(min(x, y) + 1)), 2 ** (x + y))) if x + y else Fraction(1)
                rng, hits = np.random.default_rng(12345), 0
                for _ in range(30):
                    hits += int((np.abs(rng.choice([-1.0, 1.0], (1000, d.size)) @ d) >= abs(d.sum()) - 1e-9).sum())
                back = [t for t in sorted(set(kind[q].tolist())) if abs(g := d[kind[q] == t].mean()) >= 0.05 - 1e-12 and np.sign(g) == -np.sign(d.mean()) != 0]
                table.append([{"split": s, "a": names[a], "b": names[b], "diff": r4(d.mean()), "only_a": x, "only_b": y, "p_exact": 0, "p_holm": 0,
                               "p_mean": r4((hits + 1) / 30001), "reversed_kinds": back, "verdict": "unclear"}, p])
    done = Fraction(0)
    for rank, (row, p) in enumerate(sorted(table, key=lambda t: t[1])):
        done = max(done, min(Fraction(1), p * (len(table) - rank)))
        if done < Fraction(1, 20):
            row["verdict"] = row["a"] if row["only_a"] > row["only_b"] else row["b"]
        row["p_exact"], row["p_holm"] = r4(p), r4(done)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"models": models, "comparisons": [row for row, _ in table]}, f, indent=2, ensure_ascii=False)


main()
