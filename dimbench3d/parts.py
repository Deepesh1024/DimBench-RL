"""Parametric CAD parts whose geometry is known exactly.

Three families, each built as a real B-rep solid with CadQuery (OpenCascade):
  plate    : rectangular plate, a grid of through or blind holes, optional rectangular pocket   (train/test)
  bracket  : L-bracket, through holes in the base and in the upright flange                     (train/test)
  stepped  : block with a shoulder cut on one end, counterbored through holes                    (hard only)

Coordinates: x along length L, y along width W, z up. Every part sits in x>=0, y>=0, z>=0 with a corner
at the origin. All sizes are in mm on a 0.5 mm grid, so every printed dimension is exact.
"""
import math
import random
from dataclasses import dataclass, field, replace

import cadquery as cq


@dataclass
class HoleGroup:
    axis: str            # "z" (drilled down from a face) or "y" (drilled through the flange)
    centres: list        # [(a, b)]: (x, y) for axis z, (x, z) for axis y
    d: float
    entry: float         # z of the entry face (axis z) or y of the entry face (axis y)
    length: float        # material length along the axis at the hole (through length)
    depth: float = None  # None = through, otherwise drilled depth (flat bottom)
    cbore_d: float = None
    cbore_depth: float = None

    @property
    def through(self):
        return self.depth is None

    def volume(self):
        h = self.length if self.through else self.depth
        r = self.d / 2
        v = math.pi * r * r * h
        if self.cbore_d:
            v += math.pi * ((self.cbore_d / 2) ** 2 - r * r) * self.cbore_depth
        return v * len(self.centres)


@dataclass
class Part:
    family: str
    L: float
    W: float
    H: float                      # overall height (bounding box z)
    p: dict                       # family parameters
    holes: list = field(default_factory=list)

    @property
    def n_holes(self):
        return sum(len(g.centres) for g in self.holes)

    @property
    def n_blind(self):
        return sum(len(g.centres) for g in self.holes if not g.through)

    def volume(self):
        """Analytic volume in mm^3 (checked against the CAD kernel in build())."""
        p = self.p
        if self.family == "plate":
            v = self.L * self.W * p["T"]
            if p.get("pocket"):
                x0, y0, pl, pw, pd = p["pocket"]
                v -= pl * pw * pd
        elif self.family == "bracket":
            v = self.L * self.W * p["t1"] + self.L * p["t2"] * (self.H - p["t1"])
        else:
            v = self.L * self.W * self.H - p["sl"] * self.W * p["sh"]
        return v - sum(g.volume() for g in self.holes)


def _grid(r, n_max, lo, hi, d, edge):
    """Evenly pitched positions in [lo, hi] with at least `edge` mm of material outside each hole."""
    for _ in range(50):
        n = r.randint(1, n_max)
        a, b = int(2 * (lo + edge + d / 2)), int(2 * (hi - edge - d / 2))
        if b < a:
            return [round(lo + hi)/2]
        if n == 1:
            return [r.randint(a, b) / 2]
        first = r.randint(int(2 * (lo + edge + d / 2)), int(2 * (lo + edge + d / 2)) + 8) / 2
        room = hi - edge - d / 2 - first
        pitch_max = room / (n - 1)
        if pitch_max < d + 3:
            continue
        pitch = r.randint(int(math.ceil(d + 3)), int(pitch_max)) if pitch_max >= d + 3 else None
        if pitch:
            return [first + k * pitch for k in range(n)]
    return [round((lo + hi) / 2 * 2) / 2]


def sample(family, r: random.Random):
    if family == "plate":
        L, W = r.randint(12, 30) * 5, r.randint(8, 20) * 5
        T = r.choice((6, 8, 10, 12, 15, 20))
        d = r.choice((4, 5, 6, 8, 10, 12))
        pocket = None
        x_hi = L
        if r.random() < 0.5 and L >= 90:
            pl, pw = r.randint(4, int(L * 0.4 / 5)) * 5, r.randint(3, int((W - 12) / 5)) * 5
            pd = r.choice([v for v in (2, 3, 4, 5, 6) if v < T - 2])
            x0 = L - 8 - pl - r.randint(0, 4) * 2
            y0 = r.randint(int(2 * 6), int(2 * (W - 6 - pw))) / 2
            pocket = (x0, y0, pl, pw, pd)
            x_hi = x0 - 2
        xs = _grid(r, 3, 0, x_hi, d, 5)
        ys = _grid(r, 2, 0, W, d, 5)
        blind = r.random() < 0.4
        depth = r.choice([v for v in range(3, T) if v <= T - 2]) if blind else None
        g = HoleGroup("z", [(x, y) for y in ys for x in xs], d, entry=T, length=T, depth=depth)
        return Part("plate", L, W, T, {"T": T, "pocket": pocket, "xs": xs, "ys": ys}, [g])

    if family == "bracket":
        L, W = r.randint(10, 24) * 5, r.randint(8, 16) * 5
        t1, t2 = r.choice((5, 6, 8, 10)), r.choice((5, 6, 8, 10))
        H = r.randint(8, 18) * 5
        d1, d2 = r.choice((5, 6, 8, 10)), r.choice((5, 6, 8))
        xs1 = _grid(r, 3, 0, L, d1, 5)
        ys1 = _grid(r, 1, 0, W - t2, d1, 4)
        xs2 = _grid(r, 3, 0, L, d2, 5)
        zs2 = _grid(r, 1, t1, H, d2, 4)
        g1 = HoleGroup("z", [(x, y) for y in ys1 for x in xs1], d1, entry=t1, length=t1)
        g2 = HoleGroup("y", [(x, z) for z in zs2 for x in xs2], d2, entry=W - t2, length=t2)
        return Part("bracket", L, W, H, {"t1": t1, "t2": t2, "xs1": xs1, "ys1": ys1, "xs2": xs2, "zs2": zs2},
                    [g1, g2])

    # stepped (hard split only)
    L, W, H = r.randint(14, 30) * 5, r.randint(8, 16) * 5, r.randint(4, 10) * 5
    H = max(H, 20)
    d = r.choice((5, 6, 8))
    cd, cdep = d + r.choice((4, 5, 6)), r.choice((3, 4, 5))
    sl_min = max(int(L * 0.3 / 5), math.ceil((cd + 12) / 5))
    sl = r.randint(sl_min, max(sl_min, int(L * 0.55 / 5))) * 5
    sh = r.randint(2, int((H - 10) / 5)) * 5
    xs = _grid(r, 2, L - sl, L, cd, 4)
    ys = _grid(r, 2, 0, W, cd, 4)
    g = HoleGroup("z", [(x, y) for y in ys for x in xs], d, entry=H - sh, length=H - sh,
                  cbore_d=cd, cbore_depth=cdep)
    return Part("stepped", L, W, H, {"sl": sl, "sh": sh, "xs": xs, "ys": ys}, [g])


def build(part: Part) -> cq.Workplane:
    """Make the B-rep solid and check its volume against the analytic one."""
    p = part.p
    if part.family == "plate":
        s = cq.Workplane("XY").box(part.L, part.W, p["T"], centered=False)
        if p.get("pocket"):
            x0, y0, pl, pw, pd = p["pocket"]
            s = s.cut(cq.Workplane("XY").box(pl, pw, pd + 1, centered=False).translate((x0, y0, p["T"] - pd)))
    elif part.family == "bracket":
        s = cq.Workplane("XY").box(part.L, part.W, p["t1"], centered=False)
        s = s.union(cq.Workplane("XY").box(part.L, p["t2"], part.H, centered=False)
                    .translate((0, part.W - p["t2"], 0)))
    else:
        s = cq.Workplane("XY").box(part.L, part.W, part.H, centered=False)
        s = s.cut(cq.Workplane("XY").box(p["sl"] + 1, part.W + 2, p["sh"] + 1, centered=False)
                  .translate((part.L - p["sl"], -1, part.H - p["sh"])))

    for g in part.holes:
        h = (g.length if g.through else g.depth)
        for a, b in g.centres:
            if g.axis == "z":
                base, direc = cq.Vector(a, b, g.entry - h - (1 if g.through else 0)), cq.Vector(0, 0, 1)
                cyl = cq.Solid.makeCylinder(g.d / 2, h + (2 if g.through else 1), base, direc)
                s = s.cut(cq.Workplane("XY").add(cyl))
                if g.cbore_d:
                    cb = cq.Solid.makeCylinder(g.cbore_d / 2, g.cbore_depth + 1,
                                               cq.Vector(a, b, g.entry - g.cbore_depth), direc)
                    s = s.cut(cq.Workplane("XY").add(cb))
            else:
                cyl = cq.Solid.makeCylinder(g.d / 2, h + 2, cq.Vector(a, g.entry - 1, b), cq.Vector(0, 1, 0))
                s = s.cut(cq.Workplane("XY").add(cyl))

    v_cad, v_formula = s.val().Volume(), part.volume()
    if abs(v_cad - v_formula) > 1e-6 * v_formula + 1e-3:
        raise AssertionError(f"volume mismatch {part.family}: CAD {v_cad:.3f} vs formula {v_formula:.3f}")
    return s


def mutate(part: Part, r: random.Random):
    """A visibly different part of the same family, for multiple-choice distractors."""
    p = dict(part.p)
    holes = [replace(g, centres=list(g.centres)) for g in part.holes]
    kind = r.choice(("mirror", "count", "move"))
    if part.family == "stepped" and kind == "mirror":
        kind = "move"  # mirroring in x would put the holes on the high side of the step
    g = holes[0]
    edge_d = g.cbore_d or g.d
    if kind == "mirror":  # mirror the hole layout along x: needs spatial reasoning to rule out
        g.centres = [(part.L - a, b) for a, b in g.centres]
        if part.family == "plate" and p.get("pocket"):
            x0, y0, pl, pw, pd = p["pocket"]
            p["pocket"] = (part.L - x0 - pl, y0, pl, pw, pd)
    elif kind == "count":  # drop one column of holes, or add one more column
        xs = sorted({a for a, _ in g.centres})
        if len(xs) > 1 and r.random() < 0.6:
            g.centres = [(a, b) for a, b in g.centres if a != xs[-1]]
        else:
            step = (xs[1] - xs[0]) if len(xs) > 1 else g.d + 6
            new = xs[-1] + step
            limit = part.L - edge_d / 2 - 4
            if part.family == "plate" and p.get("pocket"):
                limit = p["pocket"][0] - g.d / 2 - 2
            if new > limit:
                g.centres = [(a, b) for a, b in g.centres if a != xs[-1]] or g.centres[:0]
            else:
                g.centres += [(new, b) for a, b in g.centres if a == xs[-1]]
        if not g.centres:
            return None
    else:  # move: in the y direction for z-holes, in z for flange holes
        if part.family == "bracket":
            g = holes[1]
            zs = sorted({b for _, b in g.centres})
            shift = (part.H - zs[-1]) * 0.5 if zs[-1] < (part.H + part.p["t1"]) / 2 else -(zs[0] - part.p["t1"]) * 0.5
            g.centres = [(a, round(2 * (b + shift)) / 2) for a, b in g.centres]
        else:
            g.centres = [(a, part.W - b) for a, b in g.centres]
    new = replace(part, p=p, holes=holes)
    if _signature(new) == _signature(part):
        return None
    return new


def _signature(part):
    return tuple(sorted((g.axis, round(a, 1), round(b, 1)) for g in part.holes for a, b in g.centres)) + \
        ((part.p.get("pocket"),) if part.family == "plate" else ())
