"""Milled blocks, turned shafts and turned flanges, built as B-rep solids with CadQuery.

Every part is sampled from a few parameters on a 0.5 mm grid, so every printed size is exact. `features(part)`
is the answer key: the hole table, the turned profile and the stock envelope, all taken from the parameters.

Coordinates
  block  : x along L, y along W, z up, corner at the origin
  shaft  : axis along x from 0 to the overall length, centred on y = z = 0
  flange : axis along z, flange face at z = 0, centred on x = y = 0
"""
import math
import random
from dataclasses import dataclass, field

import cadquery as cq

# ISO metric coarse threads: nominal -> (pitch, tap drill)
THREADS = {3: (0.5, 2.5), 4: (0.7, 3.3), 5: (0.8, 4.2), 6: (1.0, 5.0), 8: (1.25, 6.8), 10: (1.5, 8.5), 12: (1.75, 10.2)}
# ISO 4762 socket head cap screws: nominal -> (clearance hole, counterbore diameter, counterbore depth)
CBORES = {4: (4.5, 8, 4.4), 5: (5.5, 10, 5.4), 6: (6.6, 11, 6.4), 8: (9, 15, 8.6), 10: (11, 18, 10.8)}
# ISO 10642 countersunk screws: nominal -> (clearance hole, countersink diameter at 90 degrees)
CSINKS = {4: (4.5, 9.4), 5: (5.5, 11.4), 6: (6.6, 13.4), 8: (9, 17.4), 10: (11, 21.4)}
# external threads on turned parts: nominal -> fine pitch
EXT_THREADS = {10: 1.0, 12: 1.5, 16: 1.5, 20: 1.5, 24: 2.0, 30: 2.0}


@dataclass
class Holes:
    """A pattern of identical holes drilled along -z from the top face of a block (or a flange face)."""
    kind: str                 # plain | tapped | cbore | csink
    centres: list             # [(x, y)]
    dia: float                # drilled diameter (tap drill for tapped holes)
    depth: float = None       # None = through; drilled depth otherwise
    thread: str = None        # e.g. "M8x1.25"
    thread_depth: float = None
    cbore: tuple = None       # (diameter, depth)
    csink: float = None       # countersink diameter at 90 degrees
    fit: str = None           # e.g. "H7"
    pcd: float = None         # pitch circle diameter for bolt circles

    @property
    def size(self):
        return self.thread if self.kind == "tapped" else self.dia

    def record(self):
        return {"kind": self.kind, "count": len(self.centres),
                "dia": None if self.kind == "tapped" else self.dia,
                "thread": self.thread,
                "depth": "THRU" if self.depth is None else (self.thread_depth if self.kind == "tapped" else self.depth),
                "cbore_dia": self.cbore[0] if self.cbore else None,
                "cbore_depth": self.cbore[1] if self.cbore else None,
                "csk_dia": self.csink, "fit": self.fit, "pcd": self.pcd}


@dataclass
class Part:
    family: str               # block | shaft | flange
    p: dict                   # family parameters
    holes: list = field(default_factory=list)


# ------------------------------------------------------------------------------------------------ sampling

def _pattern(r, x0, x1, y0, y1, clear, max_nx=3, max_ny=2):
    """Grid of hole centres inside [x0, x1] x [y0, y1] keeping `clear` mm from the bounds to each centre."""
    ax, bx, ay, by = x0 + clear, x1 - clear, y0 + clear, y1 - clear
    if bx < ax or by < ay:
        return None
    min_pitch = max(2 * clear - 4, 6)

    def line(a, b, n_max):
        n = r.randint(1, n_max)
        while n > 1 and (b - a) / (n - 1) < min_pitch:
            n -= 1
        if n == 1:
            return [round(r.uniform(a, b) * 2) / 2]
        pitch = math.floor((b - a) / (n - 1) * 2) / 2
        pitch = max(min_pitch, round(r.uniform(min_pitch, pitch) * 2) / 2)
        start = round(r.uniform(a, b - pitch * (n - 1)) * 2) / 2
        return [start + k * pitch for k in range(n)]

    xs, ys = line(ax, bx, max_nx), line(ay, by, max_ny)
    return [(x, y) for y in ys for x in xs]


def _hole_group(r, kind, x0, x1, y0, y1, H, max_nx=3, max_ny=2):
    if kind == "tapped":
        m = r.choice([k for k in THREADS if k <= 10])
        pitch, drill = THREADS[m]
        through = r.random() < 0.3 or H < 2 * m + 4
        td = None if through else min(r.choice((1.5, 2.0)) * m, H - 4)
        td = None if td is None else math.floor(td)
        dd = None if through else min(td + r.choice((3, 4, 5)), H - 2)
        cs = _pattern(r, x0, x1, y0, y1, m / 2 + 4, max_nx, max_ny)
        return cs and Holes("tapped", cs, drill, dd, thread=f"M{m}x{pitch:g}", thread_depth=td)
    if kind == "cbore":
        m = r.choice([k for k in CBORES if CBORES[k][2] + 4 <= H])
        d, cd, cdep = CBORES[m]
        cs = _pattern(r, x0, x1, y0, y1, cd / 2 + 4, max_nx, max_ny)
        return cs and Holes("cbore", cs, d, None, cbore=(cd, cdep))
    if kind == "csink":
        m = r.choice([k for k in CSINKS if (CSINKS[k][1] - CSINKS[k][0]) / 2 + 3 <= H])
        d, csd = CSINKS[m]
        cs = _pattern(r, x0, x1, y0, y1, csd / 2 + 4, max_nx, max_ny)
        return cs and Holes("csink", cs, d, None, csink=csd)
    d = r.choice((4, 5, 6, 8, 10, 12))
    fit = "H7" if r.random() < 0.3 else None
    through = r.random() < 0.6 or H < 8
    dep = None if through else r.randint(max(3, int(H * 0.3)), max(3, int(H - 3)))
    cs = _pattern(r, x0, x1, y0, y1, d / 2 + 4, max_nx, max_ny)
    return cs and Holes("plain", cs, d, dep, fit=fit)


def sample(family, r: random.Random):
    if family == "block":
        for _ in range(40):
            L, W, H = r.randint(14, 40) * 5, r.randint(8, 24) * 5, r.choice((10, 12, 15, 20, 25, 30, 40, 50))
            ch = r.choice((None, None, 1, 2, 3))
            nz = r.choice((1, 2, 2, 3)) if L >= 100 else r.choice((1, 2))
            zones = [L * k / nz for k in range(nz + 1)]
            want_bore = r.random() < 0.3
            if want_bore:
                other = r.sample(["plain", "tapped", "cbore", "csink", "pocket"], nz - 1)
                bi = r.randrange(nz)
                kinds = other[:bi] + ["bore"] + other[bi:]
            else:
                kinds = r.sample(["plain", "tapped", "cbore", "csink", "pocket"], nz)
            holes, pocket, ok = [], None, True
            for k, kind in enumerate(kinds):
                x0, x1 = zones[k] + (ch or 0), zones[k + 1] - (ch or 0)
                if kind == "pocket":
                    pl = max(10, math.floor((x1 - x0 - 12) * r.uniform(0.5, 1.0) / 5) * 5)
                    pw = max(10, math.floor((W - 12) * r.uniform(0.4, 0.9) / 5) * 5)
                    pd = r.choice([v for v in (2, 3, 4, 5, 6, 8, 10) if v <= H - 4] or [2])
                    if pl > x1 - x0 - 12 or pw > W - 12:
                        ok = False
                        break
                    px = round(r.uniform(x0 + 6, x1 - 6 - pl) * 2) / 2
                    py = round(r.uniform(6, W - 6 - pw) * 2) / 2
                    pocket = (px, py, pl, pw, pd)
                elif kind == "bore":
                    cands = [v for v in (16, 18, 20, 22, 24, 25, 28, 30, 32, 35, 40) if v <= min(x1 - x0, W) - 12]
                    if not cands:
                        ok = False
                        break
                    bd = r.choice(cands)
                    clr = bd / 2 + 6
                    cx = round(r.uniform(x0 + clr, x1 - clr) * 2) / 2
                    cy = round(r.uniform(clr, W - clr) * 2) / 2
                    fit = "H7" if r.random() < 0.5 else None
                    holes.append(Holes("plain", [(cx, cy)], bd, None, fit=fit))
                else:
                    g = _hole_group(r, kind, x0, x1, 0, W, H)
                    if not g:
                        ok = False
                        break
                    holes.append(g)
            if ok and (holes or pocket):
                return Part("block", {"L": L, "W": W, "H": H, "chamfer": ch, "pocket": pocket}, holes)
        raise RuntimeError("could not sample a block")

    if family == "shaft":
        for _ in range(40):
            n = r.randint(2, 4)
            dmax = r.choice((20, 25, 30, 35, 40, 50))
            dias, d = [], dmax
            peak = r.randrange(n)
            for k in range(n):
                dias.append(dmax if k == peak else None)
            for k in range(peak - 1, -1, -1):
                dias[k] = r.choice([v for v in (10, 12, 15, 16, 17, 20, 24, 25, 30, 35, 40) if v <= dias[k + 1] - 4] or [10])
            for k in range(peak + 1, n):
                dias[k] = r.choice([v for v in (10, 12, 15, 16, 17, 20, 24, 25, 30, 35, 40) if v <= dias[k - 1] - 4] or [10])
            if any(abs(a - b) < 4 for a, b in zip(dias, dias[1:])):
                continue
            lens = [r.randint(3, 12) * 5 for _ in range(n)]
            p = {"dias": dias, "lens": lens, "chamfer": r.choice((0.5, 1, 1, 1.5)), "tols": [None] * n,
                 "thread": None, "groove": None, "cross": None}
            for k in r.sample(range(n), r.randint(0, min(2, n))):
                p["tols"][k] = r.choice(("h6", "g6", "k6", "h7", "±0.02", "±0.05"))
            end = r.choice((0, n - 1))
            if r.random() < 0.6 and dias[end] in EXT_THREADS and lens[end] >= 15:
                tl = min(lens[end], r.randint(3, 6) * 5)
                p["thread"] = (end, f"M{dias[end]}x{EXT_THREADS[dias[end]]:g}", tl)
                p["tols"][end] = None
            cands = [k for k in range(n) if lens[k] >= 15 and (not p["thread"] or k != p["thread"][0])]
            if cands and r.random() < 0.5:
                k = r.choice(cands)
                w = r.choice((2, 2.5, 3, 4))
                gd = dias[k] - r.choice((1, 2, 3))
                x = sum(lens[:k]) + round(r.uniform(4, lens[k] - 4 - w) * 2) / 2
                p["groove"] = (k, x, w, gd)
            cands = [k for k in range(n) if lens[k] >= 12 and dias[k] >= 15 and (not p["thread"] or k != p["thread"][0])
                     and (not p["groove"] or k != p["groove"][0])]
            if cands and r.random() < 0.5:
                k = r.choice(cands)
                cd = r.choice([v for v in (3, 4, 5, 6, 8) if v <= dias[k] * 0.35 and v + 8 <= lens[k]] or [3])
                x = sum(lens[:k]) + round(r.uniform(cd / 2 + 3, lens[k] - cd / 2 - 3) * 2) / 2
                p["cross"] = (k, x, cd)
            return Part("shaft", p)
        raise RuntimeError("could not sample a shaft")

    # flange (hard split only)
    D = r.choice((60, 70, 80, 90, 100, 110, 120, 140, 160))
    T = r.choice((8, 10, 12, 15, 20))
    bore = r.choice([v for v in (10, 12, 15, 16, 20, 25, 30, 35, 40, 50) if v <= D * 0.4])
    hub = None
    if r.random() < 0.6:
        hd = r.choice([v for v in range(int(bore + 10), int(D * 0.6) + 1, 5)] or [bore + 10])
        hub = (hd, r.choice((5, 8, 10, 12, 15)))
    inner = (hub[0] if hub else bore) / 2
    nb = r.choice((3, 4, 6, 8))
    m = r.choice([k for k in CBORES if CBORES[k][0] < (D / 2 - inner) * 0.5] or [4])
    bd = CBORES[m][0]
    pcd = round(r.uniform(2 * inner + bd + 8, D - bd - 8) / 5) * 5
    pcd = min(max(pcd, math.ceil((2 * inner + bd + 8) / 5) * 5), math.floor((D - bd - 8) / 5) * 5)
    a0 = r.choice((0, 180 / nb))
    cs = [(round(pcd / 2 * math.cos(math.radians(a0 + 360 * k / nb)), 6),
           round(pcd / 2 * math.sin(math.radians(a0 + 360 * k / nb)), 6)) for k in range(nb)]
    holes = [Holes("plain", cs, bd, None, pcd=pcd), Holes("plain", [(0, 0)], bore, None, fit=r.choice(("H7", "H7", None)))]
    return Part("flange", {"D": D, "T": T, "hub": hub, "chamfer": r.choice((None, 1, 1.5)), "start": a0}, holes)


# -------------------------------------------------------------------------------------------------- solids

def _cut_holes(s, holes, top):
    for g in holes:
        for x, y in g.centres:
            depth = g.depth if g.depth is not None else None
            h = depth if depth is not None else top + 2
            z0 = top - h if depth is not None else -1
            s = s.cut(cq.Workplane("XY").add(cq.Solid.makeCylinder(g.dia / 2, h + 1, cq.Vector(x, y, z0), cq.Vector(0, 0, 1))))
            if g.cbore:
                s = s.cut(cq.Workplane("XY").add(cq.Solid.makeCylinder(
                    g.cbore[0] / 2, g.cbore[1] + 1, cq.Vector(x, y, top - g.cbore[1]), cq.Vector(0, 0, 1))))
            if g.csink:
                r1 = g.csink / 2 + 1
                s = s.cut(cq.Workplane("XY").add(cq.Solid.makeCone(
                    r1, g.dia / 2, r1 - g.dia / 2, cq.Vector(x, y, top + 1), cq.Vector(0, 0, -1))))
    return s


def build(part: Part) -> cq.Workplane:
    p = part.p
    if part.family == "block":
        s = cq.Workplane("XY").box(p["L"], p["W"], p["H"], centered=False)
        if p["chamfer"]:
            s = s.edges("|Z").chamfer(p["chamfer"])
        if p["pocket"]:
            x0, y0, pl, pw, pd = p["pocket"]
            s = s.cut(cq.Workplane("XY").box(pl, pw, pd + 1, centered=False).translate((x0, y0, p["H"] - pd)))
        return _cut_holes(s, part.holes, p["H"])

    if part.family == "shaft":
        x, s = 0.0, None
        for d, l in zip(p["dias"], p["lens"]):
            c = cq.Workplane("XY").add(cq.Solid.makeCylinder(d / 2, l, cq.Vector(x, 0, 0), cq.Vector(1, 0, 0)))
            s = c if s is None else s.union(c)
            x += l
        if p["chamfer"]:
            s = s.faces("<X").edges().chamfer(p["chamfer"]).faces(">X").edges().chamfer(p["chamfer"])
        if p["groove"]:
            k, gx, w, gd = p["groove"]
            ring = cq.Solid.makeCylinder(p["dias"][k] / 2 + 1, w, cq.Vector(gx, 0, 0), cq.Vector(1, 0, 0)).cut(
                cq.Solid.makeCylinder(gd / 2, w, cq.Vector(gx, 0, 0), cq.Vector(1, 0, 0)))
            s = s.cut(cq.Workplane("XY").add(ring))
        if p["cross"]:
            k, cx, cd = p["cross"]
            r = p["dias"][k] / 2 + 1
            s = s.cut(cq.Workplane("XY").add(cq.Solid.makeCylinder(cd / 2, 2 * r, cq.Vector(cx, -r, 0), cq.Vector(0, 1, 0))))
        return s

    D, T = p["D"], p["T"]
    s = cq.Workplane("XY").add(cq.Solid.makeCylinder(D / 2, T, cq.Vector(0, 0, 0), cq.Vector(0, 0, 1)))
    if p["chamfer"]:
        s = s.faces(">Z").edges().chamfer(p["chamfer"])
    top = T
    if p["hub"]:
        hd, hh = p["hub"]
        s = s.union(cq.Workplane("XY").add(cq.Solid.makeCylinder(hd / 2, hh, cq.Vector(0, 0, T), cq.Vector(0, 0, 1))))
        top = T + hh
    bolt, bore = part.holes
    s = _cut_holes(s, [bolt], T)
    return _cut_holes(s, [bore], top)


# ---------------------------------------------------------------------------------------------- answer key

def envelope(part):
    p = part.p
    if part.family == "block":
        return {"type": "prismatic", "length": p["L"], "width": p["W"], "height": p["H"]}
    if part.family == "shaft":
        return {"type": "turned", "length": sum(p["lens"]), "max_dia": max(p["dias"])}
    return {"type": "turned", "length": p["T"] + (p["hub"][1] if p["hub"] else 0), "max_dia": p["D"]}


def profile(part):
    """Turned profile of a shaft, left to right."""
    p = part.p
    segs = [{"dia": d, "length": l, "tol": t} for d, l, t in zip(p["dias"], p["lens"], p["tols"])]
    out = {"segments": segs, "thread": None, "groove": None, "cross_hole": None}
    if p["thread"]:
        k, spec, tl = p["thread"]
        out["thread"] = {"size": spec, "length": tl, "end": "left" if k == 0 else "right"}
    if p["groove"]:
        k, x, w, gd = p["groove"]
        out["groove"] = {"width": w, "dia": gd, "x": x}
    if p["cross"]:
        k, x, cd = p["cross"]
        out["cross_hole"] = {"dia": cd, "x": x}
    return out


def hole_table(part):
    if part.family == "shaft":
        c = part.p["cross"]
        return [] if not c else [{"kind": "plain", "count": 1, "dia": c[2], "thread": None, "depth": "THRU",
                                  "cbore_dia": None, "cbore_depth": None, "csk_dia": None, "fit": None, "pcd": None}]
    return [g.record() for g in part.holes]
