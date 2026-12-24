"""Hidden checks for first-angle sheets. The grader projects each part itself and looks for the views in the finished picture."""
import base64
import io
import json
import math
import random
import re
import sys

sys.path.insert(0, "/tests/repo")  # the untouched project, for the parts and their true views
import geometry as G
from dimbench_rfq import v3
from dimbench_rfq.parts import sample
from PIL import Image

from sandbox import grade, run

FIRST = [101, 102, 103, 109, 110, 111, 116, 118, 120, 123, 125, 130]
SAME = [dict(how="draw", seed=s, projection="third", conv={}) for s in (101, 104, 110)]
KEEP, REDRAWN = [2, 3, 4, 6, 11, 14], [5, 7, 15]  # only the second list has a first-angle block
DRIVER = open("/tests/driver.py").read()


def draw(jobs, path="/app/dimbench_rfq/v3.py"):
    out, why = run({"dimbench_rfq/v3.py": path}, DRIVER, jobs, 400, "/tests/repo")
    if why:
        raise ValueError(why)
    if not isinstance(out, list) or len(out) != len(jobs):
        raise ValueError("wrong number of sheets")
    return out


class Sheet:
    """One first-angle sheet of the submission, with the views that the grader found on it."""

    def __init__(self, seed, o):
        r = random.Random(seed)
        self.c, self.seed = v3.Conv(r, "extract_holes"), seed
        self.part = sample("block", r)
        p, solid = self.part.p, v3.solid_of(self.part, self.c)
        self.L, self.W, self.H, self.s, self.o = p["L"], p["W"], p["H"], float(o["scale"]), o
        if not 0.2 < self.s < 6:
            raise ValueError("impossible scale")
        img = Image.open(io.BytesIO(base64.b64decode(o["png"])))
        if img.size != (2800, 1980):
            raise ValueError(f"the sheet has another size, {img.size}")
        self.top = G.find(img, G.template(solid, (0, 0, 1), (1, 0, 0)), self.s)[0]
        self.front = [f for f in G.find(img, G.template(solid, (0, -1, 0), (1, 0, 0)), self.s, 3) if f[0] > 0.97]
        self.left = [f for f in G.find(img, G.template(solid, (-1, 0, 0), (0, -1, 0)), self.s, 3) if f[0] > 0.97]

    def boxes(self):
        s, (_, x, y) = self.s, self.top
        f = next(f for f in self.front if abs(f[1] - x) < 0.6 and f[2] > y + self.W * s)
        e = next(e for e in self.left if abs(e[2] - f[2]) < 0.6 and e[1] > f[1] + self.L * s)
        return {"view from above": (x, y, x + self.L * s, y + self.W * s), "front view": (f[1], f[2], f[1] + self.L * s, f[2] + self.H * s),
                "view from the left": (e[1], e[2], e[1] + self.W * s, e[2] + self.H * s)}


cache = {}


def sheets():
    if not cache:
        for seed, o in zip(FIRST, draw([dict(how="draw", seed=s, projection="first", conv={}) for s in FIRST])):
            if o is None:
                raise ValueError(f"sheet {seed} is not drawn any more")
            cache[seed] = Sheet(seed, o)
    return cache.values()


def not_mirrored():
    for q in sheets():
        if q.top[0] < 0.97:
            return f"sheet {q.seed}: there is no true view from above on it"


def placed():
    for q in sheets():
        try:
            q.boxes()
        except StopIteration:
            return f"sheet {q.seed}: the view from above is not straight below the front view, or the view from the left is not to the right of it"


def dimensions():
    for q in sheets():
        s, box, eps = q.s, q.boxes(), 0.3
        x0, y0, x1, y1 = box["view from above"]
        two = [a[:4] for a in q.o["arrows"] if a[4] == "<|-|>"]
        hor = [(min(a, c), max(a, c), b) for a, b, c, d in two if abs(b - d) < 1e-6]
        ver = [(min(b, d), max(b, d), a) for a, b, c, d in two if abs(a - c) < 1e-6]
        for kind, lines, k in (("horizontal", hor, 1), ("vertical", ver, 0)):
            for lo, hi, at in lines:
                for name, b in box.items():
                    if b[k] + 0.5 < at < b[k + 2] - 0.5 and lo < b[(1 - k) + 2] - 0.5 and hi > b[1 - k] + 0.5:
                        return f"sheet {q.seed}: a {kind} dimension line runs through the {name}"
                if not 4 < at < (297 if k else 420) - 4:
                    return f"sheet {q.seed}: a dimension line leaves the sheet"
        has = lambda lines, a, b, o: any(abs(lo - (o + a * s)) < eps and abs(hi - (o + b * s)) < eps for lo, hi, _ in lines)
        if not has(hor, 0, q.L, x0) or not has(ver, 0, q.W, y0) or not has(ver, 0, q.H, box["front view"][1]):
            return f"sheet {q.seed}: an overall size is missing"
        if q.c.ordinate:
            continue
        feats = [(sorted({a for a, _ in g.centres}), sorted({b for _, b in g.centres})) for g in q.part.holes]
        if q.part.p["pocket"]:
            a, b, pl, pw, _ = q.part.p["pocket"]
            feats.append(([a, a + pl], [b, b + pw]))
        for xs, ys in feats:
            for a, b in zip([0] + xs[:1], xs[:2]):
                if (b - a) * s >= 6 and not has(hor, a, b, x0):
                    return f"sheet {q.seed}: no dimension from x = {a} to x = {b} on the view from above"
            for a, b in zip([0] + ys[:1], ys[:2]):
                if not has(ver, a, b, y0):
                    return f"sheet {q.seed}: no dimension from y = {a} to y = {b}, measured from the front edge"


def callouts():
    for q in sheets():
        s, (_, x, y) = q.s, q.top
        tips = [((a[0] - x) / s, (a[1] - y) / s) for a in q.o["arrows"] if a[4] == "-|>"]
        for g in q.part.holes:
            rad = (g.cbore[0] if g.cbore else g.csink or g.dia) / 2
            if not any(abs(math.hypot(u - a, v - b) - rad) * s < 0.6 for u, v in tips for a, b in g.centres):
                return f"sheet {q.seed}: no callout points at a {g.kind} hole"
        k = q.part.p["chamfer"]
        if k:
            m = k * (0.5 if not q.c.round else 1 - math.sqrt(0.5))
            cuts = [(a, b) for a in (m, q.L - m) for b in (m, q.W - m)]
            if not any(math.hypot(u - a, v - b) * s < 0.35 for u, v in tips for a, b in cuts):
                return f"sheet {q.seed}: the {'radius' if q.c.round else 'chamfer'} callout does not point at a corner"


def readable():
    before = draw([dict(how="draw", seed=s, projection="first", conv={}) for s in FIRST], "/tests/repo/dimbench_rfq/v3.py")
    number = lambda t: sorted(re.findall(r"\d+(?:[.,]\d+)?", line)[0] for line in t if re.search(r"\d", line))
    for q, b in zip(sheets(), before):
        if number(q.o["dims"]) != number(b["dims"]):
            return f"sheet {q.seed}: other sizes are printed than before"
        if q.o["records"] != b["records"]:
            return f"sheet {q.seed}: the hole table changed"
    n, m = sum(q.o["clash"] for q in sheets()), sum(b["clash"] for b in before)
    if n > m + 2:
        return f"text overlaps on {n} of {len(FIRST)} sheets, before on {m}"


def others_unchanged():
    jobs = SAME + [dict(how="make", split="train", i=i) for i in KEEP + REDRAWN]
    now, before = draw(jobs), draw(jobs, "/tests/repo/dimbench_rfq/v3.py")
    for j, a, b in zip(jobs, now, before):
        if j["how"] == "make" and j["i"] in REDRAWN:
            x, y = json.loads(a["item"]), json.loads(b["item"])
            if set(x) != set(y) or any(x[k] != y[k] for k in ("split", "id", "kind", "scorer", "stage")):
                return f"train {j['i']}: the item has other fields than before"
        elif a != b:
            return f"{'third-angle block ' + str(j['seed']) if j['how'] == 'draw' else 'train ' + str(j['i'])} changed"


if __name__ == "__main__":
    grade([("first-angle sheets show the true view from above", not_mirrored), ("the views are where first angle puts them", placed),
           ("sizes are measured from the front edge, outside the views", dimensions), ("callouts point at their holes and corners", callouts),
           ("the same sizes are printed and stay readable", readable), ("third-angle sheets and shafts are unchanged", others_unchanged)])
