"""The results table, from the saved scores. It runs no model-written code.   python table.py"""
import json
import random
import re
from pathlib import Path

H = Path(__file__).parent
read = lambda f: {r["id"]: r for r in map(json.loads, open(H / f))}
mean = lambda v: sum(v) / len(v)


def boot(v, n=4000):
    r = random.Random(0)
    m = sorted(mean([v[r.randrange(len(v))] for _ in v]) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n)]


def reading(items, codes):
    """Which printed sizes of the milled blocks were copied correctly? Read from the text of the program, without running it."""
    o = {k: [] for k in ("length", "width", "height", "hole positions across", "hole positions up")}
    near = lambda a, b: len(a) == len(b) and all(abs(p - q) < 0.01 for p, q in zip(a, b))
    axis = lambda v: [v[0]] + ([v[1] - v[0]] if len(v) > 1 else [])  # first hole, then the spacing
    for i, x in items.items():
        if x["family"] != "block":
            continue
        text = codes[i]["text"]
        box = re.search(r"\.box\(([\d.]+), ([\d.]+), ([\d.]+)", text)
        for k, name in enumerate(("length", "width", "height")):
            o[name].append(bool(box) and near([float(box[k + 1])], [x["part"]["p"]["LWH"[k]]]))
        got = re.findall(r"pushPoints\(\[\(([\d.]+)(?: \+ ([\d.]+) \* i)?, ([\d.]+)(?: \+ ([\d.]+) \* j)?\)", text)
        for k, g in enumerate(x["part"]["holes"]):
            q = [float(z) if z else None for z in got[k]] if k < len(got) else [None] * 4
            for name, a, c in (("hole positions across", q[:2], 0), ("hole positions up", q[2:], 1)):
                o[name].append(near([z for z in a if z is not None], axis(sorted({p[c] for p in g["centres"]}))))
    return ", ".join(f"{k} {mean(v):.1%}" for k, v in o.items())


for t in ("set2", "set1"):
    items = read(f"tests/{t}/items.jsonl")
    fam = {i: x["family"] for i, x in items.items()}
    S = {v: read(f"results/scores_{v}_{t}.jsonl") for v in ("v1", "v2")}
    print(f"{t}: {len(fam)} drawings")
    for v, s in S.items():
        assert s.keys() == fam.keys()
        lo, hi = boot([r["detail"] for r in s.values()])
        ex = lambda f: f"{sum(r['exact'] for i, r in s.items() if fam[i] == f)} of {sum(q == f for q in fam.values())}"
        print(f"  {v}: solid {mean([r['valid'] for r in s.values()]):.1%}  size {mean([r['bbox_ok'] for r in s.values()]):.1%}  detail {mean([r['detail'] for r in s.values()]):.1%} "
              f"({lo:.0%} to {hi:.0%})  exact {sum(r['exact'] for r in s.values())} of {len(s)}  blocks {ex('block')}  shafts {ex('shaft')}")
        print("      read right on blocks:", reading(items, read(f"results/codes_{v}_{t}.jsonl")))
    up = sum(S["v2"][i]["exact"] and not S["v1"][i]["exact"] for i in fam)
    down = sum(S["v1"][i]["exact"] and not S["v2"][i]["exact"] for i in fam)
    print(f"  exact only in v2: {up}, only in v1: {down}")
