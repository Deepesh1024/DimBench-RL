"""Hidden checks for the weak spot finder: 220 new files, made and checked here, plus the two examples and some odd input."""
import json
import time

import cases
from sandbox import grade, run

FILES = {"weak_spots.py": "/app/weak_spots.py"}
CLEAN, ONE, TWO = 100, 80, 40
DRIVER = """
import contextlib, io, json, time
import weak_spots
job, out = json.load(open("in.json")), []
for rows in job:
    said, t = io.StringIO(), time.time()
    with contextlib.redirect_stdout(said):
        a = weak_spots.find(json.loads(json.dumps(rows)))
    s = time.time() - t
    b = weak_spots.find(rows) if len(out) < 12 else a
    out.append({"found": a, "same": a == b, "silent": not said.getvalue(), "s": s})
json.dump(out, open("out.json", "w"))
"""
state = {}


def answers(files, timeout):
    out, why = run(FILES, DRIVER, files, timeout)
    if why:
        raise ValueError(why)
    if not isinstance(out, list) or len(out) != len(files):
        raise ValueError("wrong number of results")
    for o in out:
        if not isinstance(o["found"], list) or any(set(f) != {"kind", "feature"} for f in o["found"]):
            raise ValueError("find() must return a list of {'kind', 'feature'}")
    return out


def pairs(found):
    return sorted((f["kind"], f["feature"]) for f in found)


def hidden():
    if not state:
        state["cases"] = cases.many(20261225, CLEAN, ONE, TWO)
        state["out"] = answers([rows for rows, _ in state["cases"]], 1150)
    return [(pairs(o["found"]), pairs(a), o) for (_, a), o in zip(state["cases"], state["out"])]


def examples():
    files = [[json.loads(line) for line in open(f"/tests/examples/{n}.jsonl")] for n in ("trained_2b", "shuffled")]
    a, b = (pairs(o["found"]) for o in answers(files, 60))
    if a != [("pitch", "holes")]:
        return f"trained_2b.jsonl: found {a}"
    if b:
        return f"shuffled.jsonl: found {b}"


def clean():
    ok = sum(not got for got, want, _ in hidden() if not want)
    if ok < 0.95 * CLEAN:
        return f"{ok} of {CLEAN} files without a weak spot give an empty list, {0.95 * CLEAN:.0f} are needed"


def spots():
    ok = sum(got == want for got, want, _ in hidden() if want)
    if ok < 0.90 * (ONE + TWO):
        return f"{ok} of {ONE + TWO} files with weak spots are exactly right, {0.90 * (ONE + TWO):.0f} are needed"


def manners():
    out = [o for *_, o in hidden()]
    if not all(o["silent"] for o in out):
        return "find() prints something"
    if not all(o["same"] for o in out):
        return "find() gives another result the second time"
    s = sum(o["s"] for o in out) / len(out)
    if s >= 5:
        return f"{s:.1f} s per file"


def odd():
    q = lambda i, k, ok, **m: {"id": str(i), "kind": k, "ok": ok, "meta": m}
    files = [[], [q(0, "a", True)], [q(i, "a", i % 2 == 0) for i in range(300)], [q(i, "a", True, x=i % 4) for i in range(300)], [q(i, "a", False, x=None) for i in range(300)],
             [q(i, "a", i % 3 == 0, x=5) for i in range(300)], [q(i, "b", (i * 7919) % 100 < (90 if i % 4 < 2 else 5), x=i % 4, y=None) for i in range(300)]]
    want = [[], [], [], [], [], [], [("b", "x")]]
    got = [pairs(o["found"]) for o in answers(files, 60)]
    for k, (g, w) in enumerate(zip(got, want)):
        if g != w:
            return f"odd file {k + 1}: found {g}, expected {w}"


grade([("the two examples", examples), ("empty files, one value, missing values", odd), ("no false alarms", clean), ("finds the weak spots", spots), ("silent, repeatable, fast", manners)])
