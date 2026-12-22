"""Check generator v3's answer keys against what is printed on each sheet, and that the key scores 1.0 against itself.

    .venv-cad/bin/python check_v3.py --n 400 --workers 8
"""
import argparse
import collections
import json
from multiprocessing import Pool

from scoring import canon, norm, score


def one(i):
    from dimbench_rfq import v3
    seen = {}
    keep = v3.Sheet3.image

    def image(self, *a, **k):
        seen["text"] = [ln for t in self.ax.texts for ln in t.get_text().split("\n") if ln.strip()]
        seen["conv"] = self.c
        return keep(self, *a, **k)
    v3.Sheet3.image = image
    try:
        x = v3.make("train", i)
    finally:
        v3.Sheet3.image = keep
    ans, bad = json.loads(x["answer"]), []
    lines = [norm(t) for t in seen["text"]]
    blob = " ".join(canon(t) for t in seen["text"]) + " " + " ".join(lines)
    if score(f"<answer>{x['answer']}</answer>", x["answer"], x["scorer"]) != 1.0:
        bad.append("key does not score 1.0")
    if x["kind"] in ("read_callouts", "read_dims"):
        have = collections.Counter(lines)
        bad += [f"not printed: {s}" for s, n in collections.Counter(norm(s) for s in ans).items() if have[s] < n]
    elif x["kind"] == "read_title":
        for k, v in ans.items():
            if k == "projection":
                ok = (v is None) == (seen["conv"].projection == "none")
            elif v is None:
                ok = not (k == "roughness" and "SURFACEROUGHNESS" in blob)
            else:
                ok = norm(v) in blob
            if not ok:
                bad.append(f"title {k}={v}")
    else:
        def leaves(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k not in ("count", "type", "kind", "end"):
                        yield from leaves(v)
            elif isinstance(o, list):
                for v in o:
                    yield from leaves(v)
            elif o is not None:
                yield o
        for v in leaves(ans):
            t = norm(f"{v:g}" if isinstance(v, (int, float)) else v)
            if t == "THRU":
                ok = any(w in blob for w in ("THRU", "贯穿"))
            else:
                ok = t in blob
            if not ok and not (seen["conv"].drop_overall and x["family"] == "shaft"):
                bad.append(f"{x['kind']} value not printed: {v}")
    return i, x["kind"], bad, {k: bool(getattr(seen["conv"], k)) for k in ("dual", "ordinate", "zh", "per_hole", "tapdrill", "no_depth", "stacked", "round", "marks", "iso")} | {"noproj": seen["conv"].projection == "none"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with Pool(a.workers) as p:
        out = p.map(one, range(a.n), chunksize=5)
    kinds, conv = collections.Counter(o[1] for o in out), sum((collections.Counter({k: int(v) for k, v in o[3].items()}) for o in out), collections.Counter())
    bad = [o for o in out if o[2]]
    print("kinds", dict(kinds))
    print("conventions, share of sheets", {k: round(v / a.n, 2) for k, v in conv.items()})
    print(f"{len(bad)} of {a.n} items failed")
    for o in bad[:20]:
        print(o[0], o[1], o[2][:4])
    raise SystemExit(bool(bad))
