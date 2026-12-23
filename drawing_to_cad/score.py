"""Score CadQuery programs against the true solids.

    python score.py --set tests/set2 --codes results/codes_v2_set2.jsonl [--jobs 2] [--timeout 60]

iou: overlap of the two solids. detail: 1 for the right part, 0 for its plain stock (box or cylinder), for nothing at all, or worse.
exact: the wrong material, extra plus missing, is less than 0.01% of the part.

Runs each program in its own process with a time limit. That is a limit, not a sandbox: run code written
by a model only on a throwaway machine such as a Colab session.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def judge(code, truth, stock, say):
    import cadquery as cq
    from solids import overlap
    out = {"ran": False, "valid": False, "iou": 0.0, "detail": 0.0}
    ns = {"cq": cq, "cadquery": cq, "__name__": "__main__"}
    try:
        exec(compile(code, "answer.py", "exec"), ns)
    except BaseException as e:
        return say(dict(out, error=f"{type(e).__name__}: {e}"[:200]))
    res = ns.get("result")
    if res is None:
        return say(dict(out, error="no variable called result"))
    out["ran"] = True
    try:
        shape = cq.Compound.makeCompound([x for x in res.vals() if isinstance(x, cq.Shape)]) if isinstance(res, cq.Workplane) else res
        solids = shape.Solids()
        if not solids:
            return say(dict(out, error="result has no solid"))
        s = solids[0]
        for x in solids[1:]:
            s = s.fuse(x)
        t = cq.importers.importStep(truth).val()
        corner = lambda q: (lambda b: q.translate(cq.Vector(-b.xmin, -b.ymin, -b.zmin)))(q.BoundingBox())
        s, t = corner(s), corner(t)
        bs, bt = s.BoundingBox(), t.BoundingBox()
        vs, vt = s.Volume(), t.Volume()
        common = overlap(s, t, vs, vt, max(bt.xlen, bt.ylen, bt.zlen))[1]
        wrong = vs + vt - 2 * common  # material present in one solid and missing in the other
        say(dict(out, valid=bool(s.isValid() and vs > 0), iou=max(0.0, min(1.0, common / (vs + vt - common))),
                 detail=max(0.0, min(1.0, 1 - wrong / min(stock - vt, vt))), wrong=max(0.0, wrong) / vt, vol=vs, vol_true=vt,
                 bbox=[bs.xlen, bs.ylen, bs.zlen], bbox_true=[bt.xlen, bt.ylen, bt.zlen]))
    except BaseException as e:
        say(dict(out, error=f"{type(e).__name__}: {e}"[:200]))


def serve(timeout):
    """Loads CadQuery once, then judges each answer in a fresh fork, so a crash or an endless loop costs one answer."""
    import os
    import resource
    import signal
    import cadquery  # noqa: F401
    import solids  # noqa: F401
    for line in sys.stdin:
        rec, truth, stock = json.loads(line)
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r)
            signal.alarm(timeout)  # the default action kills the process
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout))
                os.chdir(tempfile.mkdtemp())
                sys.stdout = sys.stderr = open(os.devnull, "w")
                judge(program(rec["text"]), truth, stock, lambda d: os.write(w, json.dumps(d).encode()))
            finally:
                os._exit(0)
        os.close(w)
        with os.fdopen(r, "rb") as f:
            data = f.read()
        _, st = os.waitpid(pid, 0)
        d = json.loads(data) if data else {"ran": False, "valid": False, "iou": 0.0, "detail": 0.0,
                                           "error": "timeout" if os.WIFSIGNALED(st) and os.WTERMSIG(st) in (14, 24) else "crash"}
        print("@@" + json.dumps(dict(d, id=rec["id"])), flush=True)


def program(text):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", text, re.S)
    return max(m, key=len) if m else text


def score_part(job):
    jobs, timeout = job
    p = subprocess.run([sys.executable, __file__, "--serve", str(timeout)], input="".join(json.dumps(x) + "\n" for x in jobs),
                       capture_output=True, text=True, timeout=60 + timeout * len(jobs))
    return [json.loads(x[2:]) for x in p.stdout.splitlines() if x.startswith("@@")]


if __name__ == "__main__":
    if sys.argv[1] == "--serve":
        serve(int(sys.argv[2]))
        sys.exit()
    a = argparse.ArgumentParser()
    a.add_argument("--set", default="tests/set1")
    a.add_argument("--codes", required=True)
    a.add_argument("--jobs", type=int, default=2)
    a.add_argument("--timeout", type=int, default=20)
    a = a.parse_args()
    d = Path(a.set).resolve()
    stock = {}
    for x in map(json.loads, open(d / "items.jsonl")):
        l, w, h = x["bbox"]
        stock[x["id"]] = l * w * h if x["family"] == "block" else l * w * w * math.pi / 4
    todo = [(r, str(d / f"{r['id']:03d}.step"), stock[r["id"]]) for r in map(json.loads, open(a.codes))]
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = [r for part in ex.map(score_part, [(todo[k::a.jobs], a.timeout) for k in range(a.jobs)]) for r in part]
    rows.sort(key=lambda r: r["id"])
    assert len(rows) == len(todo), f"{len(rows)} scores for {len(todo)} answers"
    for r in rows:
        r["bbox_ok"] = bool(r.get("bbox")) and all(abs(p - q) <= 0.01 * q + 0.05 for p, q in zip(r["bbox"], r["bbox_true"]))
        if not r["valid"]:
            r["iou"] = r["detail"] = 0.0
        r["exact"] = r["valid"] and r.get("wrong", 1) < 1e-4
    Path(a.codes.replace("codes_", "scores_")).write_text("".join(json.dumps(x) + "\n" for x in rows))
    mean = lambda k: round(sum(r[k] for r in rows) / len(rows), 4)
    print(json.dumps({"file": a.codes, "n": len(rows), **{k: mean(k) for k in ("ran", "valid", "bbox_ok", "iou", "detail", "exact")}}))
