"""A second score for DimBench-RFQ that gives nothing for blank fields.

The benchmark's score (scoring.py) counts a `null` on a field that is blank on the drawing as a right field, so part of
it can be had without looking at the drawing. This score counts only values: the values printed on the drawing and the
values the model gave.

    right      a value on the drawing, given correctly
    wrong      a value on the drawing, given as something else
    left out   a value on the drawing, not given (null, key missing, or the whole row missing)
    invented   a value given where the drawing has none (blank field, extra key, extra row)

    precision = right / (right + wrong + invented)      of what the model said, how much is true
    recall    = right / (right + wrong + left out)      of what the drawing says, how much the model found
    score     = 2 right / (2 right + 2 wrong + left out + invented)       their harmonic mean, F1

So leaving a value out costs once, a wrong value costs twice (the true value is missing and a false one is there), and
answering null everywhere scores 0. The list tasks (read_callouts, read_dims) were already scored this way.
scoring.py is unchanged: it stays the benchmark's score and the training reward.

    python filled_score.py --dir results_rfq2                 tables for every saved run, nothing is rewritten
    python filled_score.py --dir results_rfq2 --test          the checks of this file, then the tables

Written in December 2026, after Son Dao VT, RMIT University (github.com/SonDaoRM), pointed out that blanks earn credit and
that omissions were not visible.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

from scoring import (_gdt_list, _gdt_tol, _gdt_type, _is_null, flatten, match, parse_json, score, score_multiset)

NAMES = ("right", "wrong", "left out", "invented")


def f1(c):
    right, wrong, left, invented = c
    d = 2 * right + 2 * wrong + left + invented
    return 2 * right / d if d else 1.0


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def count_fields(pred, gt):
    g, p = flatten(gt), flatten(pred) if isinstance(pred, (dict, list)) else {}
    right = wrong = left = 0
    for k, v in g.items():
        if v is None:
            continue
        if match(p.get(k), v):                                     # first: the printed value can be the word "None"
            right += 1
        elif _is_null(p.get(k)):
            left += 1
        else:
            wrong += 1
    return right, wrong, left, sum(not _is_null(v) and g.get(k) is None for k, v in p.items())


def count_rows(pred, gt, one=count_fields):
    """Rows matched one to one so that the most values are right (exact, not greedy)."""
    pred = pred if isinstance(pred, list) else []
    junk = sum(not isinstance(x, dict) for x in pred)              # an entry that is not a row: one invented value
    pred = [x for x in pred if isinstance(x, dict)]
    table = [[one(p, g) for g in gt] for p in pred]
    alone_g, alone_p = [one({}, g) for g in gt], [one(p, {}) for p in pred]
    best = {0: (0, ())}                                            # key rows used so far -> (values right, pairs)
    for i in range(len(pred)):
        new = dict(best)
        for used, (hits, pairs) in best.items():
            for j in range(len(gt)):
                if not used >> j & 1:
                    k, h = used | 1 << j, hits + table[i][j][0]
                    if k not in new or h > new[k][0]:
                        new[k] = (h, pairs + ((i, j),))
        best = new
    pairs = max(best.values(), key=lambda x: (x[0], len(x[1])))[1]
    out = (0, 0, 0, junk)
    for i, j in pairs:
        out = _add(out, table[i][j])
    for j in set(range(len(gt))) - {j for _, j in pairs}:
        out = _add(out, alone_g[j])
    for i in set(range(len(pred))) - {i for i, _ in pairs}:
        out = _add(out, alone_p[i])
    return out


def _frame(p):
    p = {str(k).strip().lower(): v for k, v in p.items()}
    zone = None if _is_null(p.get("zone")) else str(p["zone"]).strip().lower()
    return {"type": _gdt_type(p["type"]) if not _is_null(p.get("type")) else None, "tol": _gdt_tol(p.get("tol")),
            "zone": {"diameter": "dia", "ø": "dia", "spherical": "sph"}.get(zone, zone),
            "modifiers": sorted(_gdt_list(p.get("modifiers"))) or None, "datums": _gdt_list(p.get("datums"), True) or None}


def count_frame(p, g):
    p, g = _frame(p), _frame(g)
    same = lambda k: abs(p[k] - g[k]) < 1e-9 if k == "tol" else p[k] == g[k]
    return (sum(g[k] is not None and p[k] is not None and same(k) for k in g),
            sum(g[k] is not None and p[k] is not None and not same(k) for k in g),
            sum(g[k] is not None and p[k] is None for k in g), sum(g[k] is None and p[k] is not None for k in g))


def count(text, answer, scorer, ignore=()):
    """(right, wrong, left out, invented) for one answer; None for the list tasks, which have no blank fields."""
    if scorer == "multiset":
        return None
    pred, gt = parse_json(text), json.loads(answer) if isinstance(answer, str) else answer
    if ignore and isinstance(gt, dict):
        drop = {str(k).strip().lower() for k in ignore}
        gt = {k: v for k, v in gt.items() if k not in drop}
        if isinstance(pred, dict):
            pred = {k: v for k, v in pred.items() if str(k).strip().lower() not in drop}
    if scorer == "records":
        return count_rows(pred, gt)
    if scorer == "gdt":
        if isinstance(pred, dict) and len(pred) == 1 and isinstance(next(iter(pred.values())), list):
            pred = next(iter(pred.values()))
        return count_rows(pred, gt, count_frame)
    if scorer == "envelope" and "width" in gt:
        return max((count_fields(pred, g) for g in (gt, dict(gt, length=gt["width"], width=gt["length"]))), key=f1)
    return count_fields(pred, gt)


def filled_score(text, answer, scorer, ignore=()):
    if scorer == "multiset":
        pred = parse_json(text)
        return score_multiset(pred, json.loads(answer) if isinstance(answer, str) else answer) if pred is not None else 0.0
    return f1(count(text, answer, scorer, ignore)) if parse_json(text) is not None else 0.0


def without_looking(answer, scorer):
    """The best answer without the drawing: the right number of rows, every value null."""
    blank = lambda o: {k: blank(v) for k, v in o.items()} if isinstance(o, dict) else [blank(x) for x in o] if isinstance(o, list) else None
    gt = json.loads(answer)
    return "<answer>" + json.dumps([] if scorer == "multiset" else blank(gt)) + "</answer>"


def sign_flip(diff, n_perm=100_000, seed=0):
    """Paired two-sided sign-flip test, as in compare.py, with numpy."""
    import numpy as np
    nz, r = np.array([x for x in diff if abs(x) > 1e-12]), np.random.default_rng(seed)
    if not len(nz):
        return 1.0
    hits = sum(int((abs((r.integers(0, 2, (n_perm // 20, len(nz))) * 2 - 1) @ nz) >= abs(nz.sum()) - 1e-9).sum()) for _ in range(20))
    return (hits + 1) / (n_perm + 1)


def check():
    J = lambda o: "<answer>" + json.dumps(o) + "</answer>"
    bolt = dict(kind="thru", count=6, dia=9, thread=None, depth="THRU", cbore_dia=None, fit=None, pcd=80)
    bore = dict(bolt, count=1, dia=40, pcd=None)
    key = json.dumps([bolt, bore]); s = lambda p: filled_score(J(p), key, "records")
    nothing = [{k: None for k in bolt}] * 2
    assert s([bolt, bore]) == s([bore, bolt]) == 1
    assert s(nothing) == s([{}, {}]) == s([]) == 0 and score(J(nothing), key, "records") == 0.4375   # the gap: 7 of 16 for nothing
    blank_dia, wrong_dia = s([bolt, dict(bore, dia=None)]), s([bolt, dict(bore, dia=45)])
    assert 1 > s([bolt, dict(bore, fit="H7")]) > wrong_dia and 1 > blank_dia > wrong_dia > s([bolt])
    assert count(J([bolt]), key, "records") == (5, 0, 4, 0) and count(J([bolt, dict(bore, dia=45)]), key, "records") == (8, 1, 0, 0)
    assert count(J([bolt, bore, bolt]), key, "records") == (9, 0, 0, 5) and count(J([bolt, bore, "x"]), key, "records") == (9, 0, 0, 1)
    title = json.dumps(dict(title="Plate", mass=None, scale="1:2"))
    assert count(J(dict(title="plate", mass="2 kg", scale=None, x=1)), title, "fields") == (1, 0, 1, 2)
    assert filled_score("no json", title, "fields") == 0 and count("no json", title, "fields") == (0, 0, 2, 0)
    assert count(J(dict(title="Plate", scale="1:3")), title, "fields", ["scale"]) == (1, 0, 0, 0)
    none = json.dumps(dict(finish="None", mass=None)); assert count(J(dict(finish="None")), none, "fields") == (1, 0, 0, 0)
    assert count(J(dict(finish=None, mass="None")), none, "fields") == (0, 0, 1, 0)
    env = json.dumps(dict(length=80, width=50, height=10)); assert filled_score(J(dict(length=50, width=80, height=10)), env, "envelope") == 1
    g = json.dumps([dict(type="flatness", tol=0.1, zone=None, modifiers=[], datums=[])])
    assert count(J([dict(type="flatness", tol="0.1", datums=["A"])]), g, "gdt") == (2, 0, 0, 1)
    print("checks passed")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", default="results_rfq2"); a.add_argument("--test", action="store_true")
    a.add_argument("--split", help="only this split")
    c = a.parse_args()
    if c.test:
        check()
    runs = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(c.dir, "outputs_*.jsonl"))):
        name, split = re.match(r"outputs_(.+?_tok\d+)_(.+)\.jsonl", os.path.basename(f)).groups()
        if c.split in (None, split):
            runs[split][name] = [json.loads(l) for l in open(f)]
    for split, R in sorted(runs.items()):
        first = next(iter(R.values())); kinds = sorted({r["kind"] for r in first}); n = len(first)
        assert all([(r["kind"], r["answer"]) for r in v] == [(r["kind"], r["answer"]) for r in first] for v in R.values())
        mean = lambda v: sum(v) / len(v)
        by = lambda v: " | ".join(f"{mean([x for x, r in zip(v, first) if r['kind'] == k]):.0%}" for k in kinds)
        print(f"\n### {c.dir}, {split}, {n} questions\n\n| run | benchmark score | filled score | precision | recall | wrong | left out | invented | filled score: " + " | ".join(kinds) + " |")
        print("|---" * (8 + len(kinds)) + "|")
        F = {}
        for name, rows in R.items():
            C = [count(r["text"], r["answer"], r["scorer"], r.get("ignore") or ()) for r in rows]
            F[name] = [filled_score(r["text"], r["answer"], r["scorer"], r.get("ignore") or ()) for r in rows]
            t = (0,) * 4
            for x in C:
                t = _add(t, x or (0,) * 4)
            right, wrong, left, inv = t; filled = right + wrong + left
            print(f"| {name} | {mean([r['score'] for r in rows]):.1%} | {mean(F[name]):.1%} | {right / (right + wrong + inv):.1%} | {right / filled:.1%} "
                  f"| {wrong} of {filled} | {left} of {filled} | {inv} | {by(F[name])} |")
        old = [score(without_looking(r["answer"], r["scorer"]), r["answer"], r["scorer"], r.get("ignore") or ()) for r in first]
        print(f"| *null everywhere, without looking* | {mean(old):.1%} | {mean([filled_score(without_looking(r['answer'], r['scorer']), r['answer'], r['scorer']) for r in first]):.1%} | | | | | | benchmark score: {by(old)} |\n")
        ours = [m for m in R if m.startswith("grpo4b_rfq2")] or [m for m in R if m.startswith("grpo")]
        for m in ours:
            for b in R:
                if b != m:
                    d = [x - y for x, y in zip(F[m], F[b])]; o = [x["score"] - y["score"] for x, y in zip(R[m], R[b])]
                    print(f"- {m} against {b}: filled score {mean(d) * 100:+.1f} points, p = {sign_flip(d):.2g} (benchmark score {mean(o) * 100:+.1f}, p = {sign_flip(o):.2g})")


if __name__ == "__main__":
    main()
