"""Hidden checks for the scoring fix. The right scores come from reference.py; the submission runs in its own process."""
import json
import math
import random
import sys

sys.path.insert(0, "/tests")
import reference as R
from sandbox import grade, run

FILES = {"scoring.py": "/app/scoring.py"}
REPO = "/tests/repo"
DRIVER = """
import json, sys
import scoring as S
out = []
for text, key, scorer, how in json.load(open("in.json")):
    try:
        if how == "item":
            v = S.item_score(text, {"answer": key, "scorer": scorer})
        elif how == "reward":
            v = S.reward_correct([[{"role": "assistant", "content": text}]], [key], scorer=[scorer])[0]
        else:
            v = S.score(text, key, scorer)
        out.append(v if isinstance(v, (int, float)) else repr(v))
    except BaseException as e:
        out.append("raised " + type(e).__name__)
json.dump(out, open("out.json", "w"))
"""
rng = random.Random(20261225)
wrap = lambda o: f"<answer>{o if isinstance(o, str) else json.dumps(o, ensure_ascii=False)}</answer>"


def same(cases, timeout=90):
    """The submission gives exactly the reference score."""
    got, why = run(FILES, DRIVER, [c + ["score"] if len(c) == 3 else c for c in cases], timeout, REPO)
    if why:
        return why
    if not isinstance(got, list) or len(got) != len(cases):
        return "wrong number of results"
    for c, g in zip(cases, got):
        want = R.score(*c[:3]) if c[2] else R.item_score(c[0], {"answer": c[1]})
        if not isinstance(g, (int, float)) or isinstance(g, bool) or abs(g - want) > 1e-9:
            return f"{c[2]}: got {g}, expected {want:.4f} for a reply of {len(c[0])} characters"


def hole():
    kind = rng.choice(["plain", "tapped", "cbore"])
    return {"kind": kind, "count": rng.randint(1, 8), "dia": rng.randint(6, 40) / 2, "thread": rng.choice(["M4x0.7", "M6x1", "M8x1.25"]) if kind == "tapped" else None,
            "depth": rng.choice(["THRU", 8, 12.5, 20])}


def frame():
    return {"type": rng.choice(["position", "flatness", "parallelism", "perpendicularity"]), "zone": rng.choice(["dia", None]), "tol": rng.choice([0.05, 0.1, 0.2]),
            "modifiers": rng.choice([[], ["M"]]), "datums": rng.sample(["A", "B", "C"], rng.randint(0, 3))}


def text():
    return rng.choice(["Ø%g THRU", "%g", "%g ±0.1", "M%g", "R%g"]) % (rng.randint(4, 300) / 2)


MAKE = {"records": hole, "multiset": text, "gdt": frame}
JUNK = {"records": ["see note 3", 7, 2.5, True, None, ["plain", 2], [], "Ø6.6"],
        "multiset": [{"text": "80"}, ["80"], {"a": {"b": 1}}, [[1, 2]], {"value": 80, "tol": None}],
        "gdt": ["position", 3, None, ["position", 0.1], True]}


def junk_cases(scorer, n=120):
    out = []
    for _ in range(n):
        key = [MAKE[scorer]() for _ in range(rng.choice([0, 1, 1, 2, 3, 5]))]
        reply = [json.loads(json.dumps(x)) for x in key]
        if reply and rng.random() < 0.4:
            reply.pop(rng.randrange(len(reply)))
        if rng.random() < 0.3:
            reply.append(MAKE[scorer]())
        for _ in range(rng.randint(1, 4)):
            reply.insert(rng.randint(0, len(reply)), rng.choice(JUNK[scorer]))
        out.append([wrap(reply), json.dumps(key, ensure_ascii=False), scorer])
    return out


def saved():
    cases = []
    for f in ("base8b_tok1024_test", "base8b_tok1024_hard", "grpo4b_rfq2_tok512_test", "grpo4b_rfq2_tok512_hard"):
        for line in open(f"/tests/repo/results_rfq2/outputs_{f}.jsonl"):
            r = json.loads(line)
            cases.append([r["text"], r["answer"], r["scorer"], rng.choice(["score", "item", "reward"])])
    return same(cases)


def plain():
    """Ordinary replies, right and wrong, for every scorer, and the older questions with one number as the answer."""
    cases = []
    for scorer in MAKE:
        for _ in range(60):
            key = [MAKE[scorer]() for _ in range(rng.randint(0, 5))]
            reply = [x if rng.random() < 0.6 else MAKE[scorer]() for x in key] + [MAKE[scorer]() for _ in range(rng.choice([0, 0, 1]))]
            cases.append([wrap(reply), json.dumps(key, ensure_ascii=False), scorer])
    for _ in range(40):
        key = {"length": rng.randint(10, 200), "width": rng.randint(10, 200), "height": rng.randint(5, 50)}
        reply = dict(key, **({"height": 1} if rng.random() < 0.3 else {}))
        if rng.random() < 0.5:
            reply["length"], reply["width"] = reply["width"], reply["length"]
        cases += [[wrap(reply), json.dumps(key), s] for s in ("envelope", "fields")]
        v = rng.randint(1, 900) / 4
        cases.append([wrap(str(rng.choice([v, v, v + 1]))), v, None, "item"])
    return same(cases)


def absurd():
    """A number with hundreds of digits is one wrong value."""
    cases, big = [], int("9" * 400)
    for _ in range(40):
        key = [hole() for _ in range(rng.randint(1, 3))]
        reply = [dict(x) for x in key]
        reply[0][rng.choice(["count", "dia"])] = big
        cases.append([wrap(reply), json.dumps(key), "records"])
        key = [frame() for _ in range(rng.randint(1, 3))]
        reply = [dict(x) for x in key]
        reply[-1]["tol"] = big
        cases.append([wrap(reply), json.dumps(key), "gdt"])
        key = {"length": 120, "width": 80, "height": 25}
        cases += [[wrap(dict(key, height=big)), json.dumps(key), s] for s in ("envelope", "fields")]
    return same(cases)


def never_raises():
    n = 100_000
    texts = ["", "no answer", "<answer>", "<answer></answer>", "<answer>null</answer>", "<answer>NaN</answer>", wrap("[NaN, Infinity, -Infinity]"), wrap("1e999"),
             wrap("[" * n + "]" * n), wrap("[" * 900 + "]" * 900), wrap("[" * 3000 + "]" * 3000), wrap('{"a":' * n + "1" + "}" * n), wrap('{"a":' * 1500 + "1" + "}" * 1500),
             wrap("text " + "[" * n + "]" * n + " text"), wrap("{" + "[" * n + "]" * n + "}"), wrap("[" * n), wrap("9" * 5000), wrap("[" + "9" * 5000 + "]"),
             wrap([int("9" * 900)]), wrap({"tol": int("9" * 900)}), wrap([{"tol": int("9" * 900), "dia": -int("9" * 900)}]), wrap("[1, 2"), wrap('{"a": }'), wrap("```json\n[]\n```"),
             wrap([[], {}, None]), wrap({}), wrap([]), wrap([{}]), wrap('"\\ud800"'), wrap('["\\ud800", {"\\ud800": "\\ud800"}]'), wrap([{"modifiers": {"a": [1]}, "datums": {"b": 2}, "type": [], "zone": {}}]),
             wrap([["x"] * 50] * 200), "<answer>" * 2000, wrap("\x00\x01"), wrap({"frames": ["x", 1]}), wrap({"frames": []}), wrap([True, False]), wrap("-"), wrap("٣")]
    keys = {"records": ["[]", json.dumps([hole(), hole()])], "multiset": ["[]", '["80", "Ø6 THRU"]'], "gdt": ["[]", json.dumps([frame()])],
            "fields": ['{"length": 10, "note": null}'], "envelope": ['{"length": 10, "width": 5, "height": 2}'], None: [12.5]}
    cases = [[t, k, s, how] for t in texts for s, ks in keys.items() for k in ks for how in (("item",) if s is None else ("score", "item"))]
    got, why = run(FILES, DRIVER, cases, 120, REPO)
    if why:
        return why
    if not isinstance(got, list) or len(got) != len(cases):
        return "wrong number of results"
    for c, g in zip(cases, got):
        if not isinstance(g, (int, float)) or isinstance(g, bool) or not math.isfinite(g) or not 0 <= g <= 1:
            return f"{c[2]}: {g} for the reply {c[0][:60]!r}"


grade([("saved replies keep their score", saved), ("ordinary replies keep their score", plain), ("junk in hole tables", lambda: same(junk_cases("records"))),
       ("junk in text lists", lambda: same(junk_cases("multiset"))), ("junk in tolerance frames", lambda: same(junk_cases("gdt"))),
       ("one absurd value costs one value", absurd), ("never raises, always 0 to 1", never_raises)])
