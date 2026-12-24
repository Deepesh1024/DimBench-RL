"""One table for several models on the same items, from the files that crashed runs leave behind. See SPEC.md."""
import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

import scoring

PATTERNS = 40_000


def read_items(path):
    items = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if item["id"] in items:
                raise SystemExit2(f"two items have the id {item['id']}")
            items[item["id"]] = item
    return items


class SystemExit2(Exception):
    pass


def read_run(folder, items):
    """The newest answer to every item, and what had to be left out."""
    best, count = {}, {"broken_lines": 0, "unknown_ids": 0, "failed_calls": 0}
    for path in sorted(p for p in folder.iterdir() if p.is_file() and p.name.endswith(".jsonl")):
        for raw in path.read_bytes().split(b"\n"):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw.decode("utf-8"))
                ident, text, time = row["id"], row["text"], row["time"]
            except (ValueError, TypeError, KeyError, RecursionError):
                count["broken_lines"] += 1
                continue
            if not isinstance(ident, str) or ident not in items:
                count["unknown_ids"] += 1
            elif not isinstance(text, str):
                count["failed_calls"] += 1
            elif ident not in best or time > best[ident][0]:
                best[ident] = (time, text)
    return {i: text for i, (_, text) in best.items()}, count


def score(text, item):
    try:
        return float(scoring.item_score(text, item))
    except Exception:  # whatever a reply does to the scorer, it is not a right answer
        return 0.0


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((p + z * z / (2 * n) - h) / d, 4), round((p + z * z / (2 * n) + h) / d, 4)]


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def sign_flip(diff):
    diff = np.array([d for d in diff if d])
    real, hits, rng = abs(diff.sum()), 0, np.random.default_rng(0)
    for _ in range(PATTERNS // 4000):
        signs = rng.integers(0, 2, (4000, len(diff)), dtype=np.int8) * 2 - 1
        hits += int((np.abs(signs @ diff) >= real - 1e-9).sum())
    return (hits + 1) / (PATTERNS + 1)


def holm(ps):
    out, worst = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        worst = max(worst, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = worst
    return out


def report(items, folders):
    splits, models, scores = {}, {}, {}
    for i in sorted(items):
        splits.setdefault(items[i]["split"], []).append(i)
    for folder in folders:
        answers, count = read_run(folder, items)
        s = scores[folder.name] = {i: score(answers[i], items[i]) if i in answers else 0.0 for i in items}
        models[folder.name] = {**count, "splits": {}}
        for split, ids in sorted(splits.items()):
            kinds, exact = {}, sum(s[i] >= 0.999 for i in ids)
            for i in ids:
                kinds.setdefault(items[i]["kind"], []).append(s[i])
            models[folder.name]["splits"][split] = {
                "n": len(ids), "missing": sum(i not in answers for i in ids), "mean": round(math.fsum(s[i] for i in ids) / len(ids), 4), "exact": exact,
                "exact_ci": wilson(exact, len(ids)), "kinds": {k: round(math.fsum(v) / len(v), 4) for k, v in sorted(kinds.items())}}
    comparisons = []
    for split, ids in sorted(splits.items()):
        for a, b in combinations(sorted(scores), 2):
            x, y = scores[a], scores[b]
            diff = math.fsum(x[i] - y[i] for i in ids) / len(ids)
            only_a = sum(x[i] >= 0.999 > y[i] for i in ids)
            only_b = sum(y[i] >= 0.999 > x[i] for i in ids)
            kinds, back = {}, []
            for i in ids:
                kinds.setdefault(items[i]["kind"], []).append(x[i] - y[i])
            for k, v in sorted(kinds.items()):
                d = math.fsum(v) / len(v)
                if abs(d) >= 0.05 - 1e-12 and d * diff < 0:
                    back.append(k)
            comparisons.append({"split": split, "a": a, "b": b, "diff": round(diff, 4), "only_a": only_a, "only_b": only_b, "p_exact": mcnemar(only_a, only_b),
                                "p_holm": 1.0, "p_mean": round(sign_flip([x[i] - y[i] for i in ids]), 4), "reversed_kinds": back, "verdict": "unclear"})
    for c, p in zip(comparisons, holm([c["p_exact"] for c in comparisons])):
        if p < 0.05:
            c["verdict"] = c["a"] if c["only_a"] > c["only_b"] else c["b"]
        c["p_exact"], c["p_holm"] = round(c["p_exact"], 4), round(p, 4)
    return {"models": models, "comparisons": comparisons}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--items", type=Path, required=True)
    a.add_argument("--runs", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    c = a.parse_args()
    try:
        items = read_items(c.items)
        folders = sorted((p for p in c.runs.iterdir() if p.is_dir()), key=lambda p: p.name)
        if not folders:
            raise SystemExit2(f"{c.runs} has no folder in it")
        text = json.dumps(report(items, folders), indent=1, ensure_ascii=False) + "\n"
    except SystemExit2 as e:
        print(e, file=sys.stderr)
        return 2
    c.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
