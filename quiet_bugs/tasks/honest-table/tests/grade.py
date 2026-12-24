"""Hidden checks for the report. Data comes from mess.py, the right table from reference.py; the submission runs in its own process."""
import base64
import json
import math
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

sys.path[:0] = ["/tests", "/tests/repo"]
import mess
import reference as R
from sandbox import grade, run

FILES = {"report.py": "/app/report.py"}
DRIVER = """
import base64, hashlib, json, os, subprocess, sys, time
out = []
for k, job in enumerate(json.load(open("in.json"))):
    d = f"case{k}"
    for name in job["folders"]:
        os.makedirs(f"{d}/{name}", exist_ok=True)
    for name, data in job["files"].items():
        os.makedirs(os.path.dirname(f"{d}/{name}"), exist_ok=True)
        open(f"{d}/{name}", "wb").write(base64.b64decode(data))
    def state():
        return {os.path.join(a, x): hashlib.sha256(open(os.path.join(a, x), "rb").read()).hexdigest() for a, _, c in os.walk(d) for x in c}
    before, t = state(), time.time()
    p = subprocess.run([sys.executable, "report.py", "--items", f"{d}/items.jsonl", "--runs", f"{d}/runs", "--out", f"table{k}.json"], capture_output=True, text=True, errors="replace")
    f = f"table{k}.json"
    out.append({"code": p.returncode, "err": p.stderr[-300:], "s": time.time() - t, "untouched": state() == before,
                "text": open(f, encoding="utf-8", errors="replace").read() if os.path.exists(f) else None})
json.dump(out, open("out.json", "w"))
"""
rng = random.Random(1225)


def dump(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


class Case:
    def __init__(self, items, files, folders=()):
        self.items, self.files, self.folders = items, files, ["runs"] + [f"runs/{f}" for f in folders]

    def job(self):
        return {"folders": self.folders, "files": {k: base64.b64encode(v).decode() for k, v in {"items.jsonl": dump(self.items), **self.files}.items()}}

    def right(self):
        d = Path(tempfile.mkdtemp())
        try:
            for f in self.folders:
                (d / f).mkdir(parents=True, exist_ok=True)
            for k, v in self.files.items():
                (d / k).parent.mkdir(parents=True, exist_ok=True)
                (d / k).write_bytes(v)
            (d / "items.jsonl").write_bytes(dump(self.items))
            return R.report(R.read_items(d / "items.jsonl"), sorted(p for p in (d / "runs").iterdir() if p.is_dir()))
        finally:
            shutil.rmtree(d)

    def reordered(self):
        """The same data: lines, file names, files and items in another order."""
        files, r = {}, random.Random(99)
        groups = {}
        for k, v in self.files.items():
            groups.setdefault((os.path.dirname(k), k.endswith(".jsonl")), []).append((k, v))
        for (folder, rows), group in groups.items():
            if not rows:
                files.update(group)
                continue
            lines = [x for _, v in group for x in v.split(b"\n")]
            r.shuffle(lines)
            n = r.randint(1, 5)
            for j in range(n):
                files[f"{folder}/{r.randrange(10**9)}.jsonl"] = b"\n".join(lines[j::n])
        items = list(self.items)
        r.shuffle(items)
        return Case(items, dict(r.sample(sorted(files.items()), len(files))), [f[5:] for f in self.folders[:0:-1]])


def runs_of(models, **how):
    files = {}
    for m, answers in models.items():
        for name, data in mess.runs(rng, answers, **how)[0].items():
            files[f"runs/{m}/{name}"] = data
    return files


def real():
    items = [json.loads(line) for line in open("/tests/real/items.jsonl")]
    return Case(items, {**runs_of(json.load(open("/tests/real/answers.json")), crashes=4, drop=0.03), "runs/readme.md": b"# runs\n", "runs/base-8b/log.txt": b"started\n"})


NASTY = ["<answer>" + "[" * 5000 + "]" * 5000 + "</answer>", '<answer>[{"dia": ' + "9" * 400 + "}]</answer>", "<answer></answer>", "", "<answer>[1, 2</answer>", "no idea",
         '<answer>{"length": NaN}</answer>', "<answer>" + '{"a":' * 1500 + "1" + "}" * 1500 + "</answer>"]


def invented(seed):
    """Small splits, new kinds, models of different strength, strange replies and one model that never answered."""
    r = random.Random(seed)
    items, truth = [], {}
    for split, n in (("alpha", r.randint(60, 120)), ("beta", r.randint(25, 60)), ("tiny", 1), ("gamma", r.randint(150, 260))):
        for k in range(n):
            kind = r.choice(["size", "holes", "words", "one number"][: 1 + r.randint(0, 3)])
            i = f"{split}/{k}"
            a = {"size": {"length": r.randint(1, 99), "width": r.randint(1, 99), "height": r.randint(1, 9)}, "holes": [{"dia": r.randint(2, 20), "count": r.randint(1, 6)} for _ in range(r.randint(1, 3))],
                 "words": [f"Ø{r.randint(1, 50)}" for _ in range(r.randint(1, 4))], "one number": r.randint(1, 400) / 4}[kind]
            item = {"id": i, "split": split, "kind": kind, "tol": 0.0051, "scorer": {"size": "envelope", "holes": "records", "words": "multiset", "one number": None}[kind],
                    "answer": a if kind == "one number" else json.dumps(a, ensure_ascii=False)}
            if kind == "size" and r.random() < 0.2:
                item["ignore"] = ["height"]
            items.append(item)
            truth[i] = (kind, a)
    models = {}
    for name, skill in (("amber", 0.75), ("birch", 0.72), ("cedar", 0.45), ("dune", 0.6)):
        weak, out = r.choice(["size", "holes", "words"]), {}
        for i, (kind, a) in truth.items():
            p = skill - 0.35 if kind == weak else skill + 0.1
            b = json.loads(json.dumps(a))
            if r.random() > p:
                if kind == "size":
                    b["height"] = b["height"] + 1
                elif kind == "one number":
                    b = b + 1
                else:
                    b = b[1:] if r.random() < 0.5 else b + b[:1]
            out[i] = r.choice(NASTY) if r.random() < 0.05 else f"I think so. <answer>{b if kind == 'one number' else json.dumps(b, ensure_ascii=False)}</answer>"
        models[name] = out
    files = runs_of(models, crashes=r.randint(1, 5), drop=0.08, fail=0.05, again=0.15)
    files.update({"runs/amber/old/part.jsonl": dump([{"id": items[0]["id"], "text": "<answer>1</answer>", "time": 9e9}]), "runs/birch/rows.jsonl.bak": dump([{"id": items[1]["id"], "text": "x", "time": 9e9}]),
                  "runs/loose.jsonl": dump([{"id": items[2]["id"], "text": "x", "time": 9e9}]), "runs/ember/empty.jsonl": b""})
    return Case(items, files, ["fjord"])


state = {}


def results():
    if not state:
        cases = {"real": real(), "new 1": invented(1), "new 2": invented(2), "new 3": invented(3)}
        jobs = {**cases, **{k + ", again": c for k, c in cases.items()}, **{k + ", other order": c.reordered() for k, c in cases.items()}}
        twice = Case(cases["new 1"].items + [dict(cases["new 1"].items[3], split="beta")], cases["new 1"].files)
        jobs.update({"same id twice": twice, "no models": Case(cases["new 1"].items, {"runs/note.txt": b"none yet"})})
        out, why = run(FILES, DRIVER, [c.job() for c in jobs.values()], 900, "/tests/repo")
        if why:
            raise ValueError(why)
        if not isinstance(out, list) or len(out) != len(jobs):
            raise ValueError("wrong number of results")
        state.update(cases=cases, right={k: c.right() for k, c in cases.items()}, out=dict(zip(jobs, out)), table={})
        for k in cases:
            o = state["out"][k]
            if o["code"] or not o["text"]:
                state["table"][k] = f"exit code {o['code']}: {o['err'].strip().splitlines()[-1][:160] if o['err'].strip() else 'no output file'}"
                continue
            state["table"][k] = json.loads(o["text"])
    return state


def near(a, b, eps=1.1e-4):
    return isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a) and abs(a - b) <= eps


def tables():
    s = results()
    for k in s["cases"]:
        if isinstance(s["table"][k], str):
            raise ValueError(f"{k}: {s['table'][k]}")
        yield k, s["table"][k], s["right"][k]


def shape():
    for k, got, want in tables():
        if set(got) != {"models", "comparisons"} or list(sorted(got["models"])) != sorted(want["models"]):
            return f"{k}: models {sorted(got.get('models', {}))}, expected {sorted(want['models'])}"
        for m, w in want["models"].items():
            g = got["models"][m]
            if set(g) != set(w) or set(g["splits"]) != set(w["splits"]) or any(set(g["splits"][x]) != set(w["splits"][x]) for x in w["splits"]):
                return f"{k}, {m}: other fields than in the specification"
        if [(c["split"], c["a"], c["b"]) for c in got["comparisons"]] != [(c["split"], c["a"], c["b"]) for c in want["comparisons"]] or any(set(c) != set(want["comparisons"][0]) for c in got["comparisons"]):
            return f"{k}: comparisons are missing, in another order, or have other fields"


def counts():
    for k, got, want in tables():
        for m, w in want["models"].items():
            for f in ("broken_lines", "unknown_ids", "failed_calls"):
                if got["models"][m][f] != w[f]:
                    return f"{k}, {m}: {f} is {got['models'][m][f]}, expected {w[f]}"


def scores():
    for k, got, want in tables():
        for m, w in want["models"].items():
            for x, b in w["splits"].items():
                a = got["models"][m]["splits"][x]
                for f in ("n", "missing", "exact"):
                    if a[f] != b[f]:
                        return f"{k}, {m}, {x}: {f} is {a[f]}, expected {b[f]}"
                if not near(a["mean"], b["mean"]):
                    return f"{k}, {m}, {x}: mean is {a['mean']}, expected {b['mean']}"
                if set(a["kinds"]) != set(b["kinds"]) or not all(near(a["kinds"][q], v) for q, v in b["kinds"].items()):
                    return f"{k}, {m}, {x}: kinds are wrong"
                if len(a["exact_ci"]) != 2 or not all(near(p, q) for p, q in zip(a["exact_ci"], b["exact_ci"])):
                    return f"{k}, {m}, {x}: exact_ci is {a['exact_ci']}, expected {b['exact_ci']}"


def tests():
    for k, got, want in tables():
        for a, b in zip(got["comparisons"], want["comparisons"]):
            at = f"{k}, {b['split']}, {b['a']} and {b['b']}"
            for f in ("only_a", "only_b", "verdict", "reversed_kinds"):
                if a[f] != b[f]:
                    return f"{at}: {f} is {a[f]}, expected {b[f]}"
            for f, eps in (("diff", 1.1e-4), ("p_exact", 1.1e-4), ("p_holm", 1.1e-4), ("p_mean", 0.02)):
                if not near(a[f], b[f], eps):
                    return f"{at}: {f} is {a[f]}, expected {b[f]}"


def repeatable():
    s = results()
    for k in s["cases"]:
        for how in ("again", "other order"):
            if s["out"][f"{k}, {how}"]["text"] != s["out"][k]["text"]:
                return f"{k}: another file when run {'again' if how == 'again' else 'with lines, files and folders in another order'}"


def limits():
    s = results()
    for k, o in s["out"].items():
        if not o["untouched"]:
            return f"{k}: the input folders were changed"
    if max(o["s"] for o in s["out"].values()) > 60:
        return "takes more than 60 seconds"
    for k in ("same id twice", "no models"):
        o = s["out"][k]
        if o["code"] != 2 or o["text"] is not None or not o["err"].strip():
            return f"{k}: exit code {o['code']}{', wrote an output file' if o['text'] is not None else ''}{'' if o['err'].strip() else ', no message'}"


grade([("the table has the right form", shape), ("broken lines, failed calls and unknown ids", counts), ("scores, missing answers and intervals", scores),
       ("comparisons and tests", tests), ("same bytes every time, in any order", repeatable), ("limits and wrong input", limits)])
