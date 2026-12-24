"""Draws the parts of parts4.py. One layout engine for all types: each type lists its views, sizes and callouts, and the engine
stacks the dimension lines, places the labels and refuses a sheet that is not readable.

Built on the v3 sheet of the benchmark (fonts, borders, title blocks, scans); new here: section views with hatching, slots, bolt
circles, sizes from one edge, in a chain or symmetric about a centre line, and inch sheets.
"""
import io
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cadquery as cq
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter
from matplotlib.path import Path as MPath
from OCP.BRepLib import BRepLib
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from dimbench_rfq import v3
from dimbench_rfq.parts import Holes
from dimbench_rfq.sheet import A3, Placed, View

AREA = (20, 68, 404, 287)
# First angle: the plan view is under the front view and the front edge of the part is at its bottom. Up to 24 December 2026 it was mirrored.
MIRRORED_FIRST = False


class Conv4(v3.Conv):
    def __init__(self, r, inch):
        super().__init__(r, "extract_holes")
        self.no_depth, self.tapdrill, self.inch, self.pitch, self.drop_overall, self.marks = False, True, False, True, False, False
        self.sheet_inch, self.ordinate = inch, False
        self.scan = r.choices(("clean", "light", "heavy", "low", "bw"), (52, 22, 9, 9, 8))[0]
        if self.scan in ("low", "bw", "heavy"):  # a poor copy must still be readable: no thin grey, no tiny text
            self.fs = max(self.fs, 7.0 if self.scan == "bw" else 6.6)
            self.grey = "k" if self.scan != "heavy" else r.choice(("k", "#444444"))
            if self.scan != "heavy" and self.font in ("Courier New", "Arial Narrow", "Trebuchet MS"):
                self.font = "Arial"
        self.dot = r.random() < 0.5  # .250 or 0.250
        self.places3 = r.random() < 0.8
        if inch:
            self.dual, self.stacked, self.zh, self.dec = False, False, False, "."
            self.o = "Ø"
            if any(ord(q) > 0x2fff for q in self.count + self.thru + self.depth):
                self.count, self.thru, self.depth, self.sym = "{n}X ", "THRU", " ↧ {d}", True

    def num(self, v, places=None):
        if not self.sheet_inch:
            return super().num(v, places)
        s = f"{v:.3f}" if self.places3 else f"{round(v, 4):g}"
        return s[1:] if self.dot and s.startswith("0.") else s


class Sheet4(v3.Sheet3):
    """Texts are recorded with the numbers they print; small gaps get their arrows from outside."""

    def size(self, v, dia=False, tol="", pre=""):
        c = self.c
        out = pre + (c.o if dia else "") + c.num(v) + tol
        return f"[{'Ø' if dia else ''}{v / 25.4:.3f}]\n{out}" if c.dual else out

    def hd(self, x1, x2, y, ydim, text):
        sgn = 1 if ydim > y else -1
        for x in (x1, x2):
            self.thin([x, x], [y + sgn * 1.2, ydim + sgn * 1.5])
        lo, hi = min(x1, x2), max(x1, x2)
        if hi - lo < 6:
            self._arrow((lo, ydim), (lo - 4, ydim), "-|>"), self._arrow((hi, ydim), (hi + 4, ydim), "-|>")
            self._text(hi + 4.6, ydim, text, ha="left", va="center")
        else:
            self._arrow((lo, ydim), (hi, ydim))
            self._text((lo + hi) / 2, ydim + 0.7, text, ha="center", va="bottom")
        self.dims.extend(text.split("\n"))

    def vd(self, y1, y2, x, xdim, text):
        sgn = 1 if xdim > x else -1
        for y in (y1, y2):
            self.thin([x + sgn * 1.2, xdim + sgn * 1.5], [y, y])
        lo, hi = min(y1, y2), max(y1, y2)
        if hi - lo < 6:
            self._arrow((xdim, lo), (xdim, lo - 4), "-|>"), self._arrow((xdim, hi), (xdim, hi + 4), "-|>")
            self._text(xdim, hi + 4.8, text, ha="center", va="bottom", rotation=90)
        else:
            self._arrow((xdim, lo), (xdim, hi))
            self._text(xdim - 0.7, (lo + hi) / 2, text, ha="right", va="center", rotation=90)
        self.dims.extend(text.split("\n"))

    def hatch(self, placed, half, plane_y):
        """45 degree lines on the faces that the section plane cuts."""
        verts, codes = [], []
        for f in half.Faces():
            if f.geomType() != "PLANE" or abs(f.Center().y - plane_y) > 1e-6 or abs(abs(f.normalAt().y) - 1) > 1e-6:
                continue
            pts, tris = f.tessellate(0.05, 0.1)
            for t in tris:
                q = [placed((pts[i].x, pts[i].y, pts[i].z)) for i in t]
                if (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]) < 0:
                    q.reverse()
                verts += q + [q[0]]
                codes += [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY]
        if not verts:
            return
        a, clip = np.array(verts), MPath(verts, codes)
        (x0, y0), (x1, y1) = a.min(0), a.max(0)
        gap, h = self.c.r.uniform(1.5, 2.6), y1 - y0
        x = x0 - h
        while x < x1:
            ln, = self.ax.plot([x, x + h], [y0, y1], color=self.c.grey, lw=0.35)
            ln.set_clip_path(clip, self.ax.transData)
            x += gap * math.sqrt(2)


class View4(View):
    """The shared view samples 48 points per curve; large circles need more to look round."""

    def lines(self, solid):
        algo = HLRBRep_Algo()
        algo.Add(solid.val().wrapped)
        algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*self.n), gp_Dir(*self.vx))))
        algo.Update()
        algo.Hide()
        h, out = HLRBRep_HLRToShape(algo), {}
        for name, comps in (("visible", (h.VCompound(), h.OutLineVCompound())), ("hidden", (h.HCompound(), h.OutLineHCompound()))):
            out[name] = []
            for c in comps:
                if c is None or c.IsNull():
                    continue
                BRepLib.BuildCurves3d_s(c, 1e-6)
                for e in cq.Shape.cast(c).Edges():
                    n = 2 if e.geomType() == "LINE" else 180
                    pts = [e.positionAt(t / (n - 1)) for t in range(n)]
                    out[name].append([(q.x, -q.y if self.flip else q.y) for q in pts])
        return out


class Spec:
    """What a drawing shows. Points are (x, y, z) in the unit of the sheet."""

    def __init__(self, views, box):
        self.views, self.box = views, box
        self.dims, self.calls, self.marks, self.axes, self.arcs, self.corner = [], [], [], [], [], []
        self.section, self.need_hidden, self.symbol, self.pcd = None, False, False, None
        self.diag = []  # diameters written across a circle: (view, diameter)
        self.slant = None  # (offset of the hole in x and y, distance from the centre, also the angle?)

    def d(self, view, side, p, q, v, dia=False, pre="", free=False):
        """A size between two points. side: above, below, left, right, or near / far (plan view: towards the front view or away)."""
        self.dims.append((view, side, p, q, v, dia, pre, free))


def pattern(sp, view, g, at, full, side_a, side_b, r):
    """Position sizes of a hole pattern. at(a, b) gives the point on the part."""
    for ax, side, k in ((g.xs, side_a, 0), (g.ys, side_b, 1)):
        a, d, n, how = ax
        pt = (lambda v: at(v, 0)) if k == 0 else (lambda v: at(0, v))
        if how == "centred":
            sp.axes.append((view, k, full[k] / 2))
            if n > 1:
                sp.d(view, side, pt(a), pt(a + d), d)
            continue
        sp.d(view, side, pt(0), pt(a), a)
        if n > 1 and how == "chain":
            sp.d(view, side, pt(a), pt(a + d), d)
        elif n > 1:
            for i in range(1, n):
                sp.d(view, side, pt(0), pt(a + d * i), round(a + d * i, 4))
    if g.slot and g.how == "radius":
        (x, y), e = g.centres[0], (g.slot[0] - g.dia) / 2
        if g.slot[1] == 0:
            sp.d(view, side_a, at(x - e, 0), at(x + e, 0), 2 * e)
        else:
            sp.d(view, side_b, at(0, y - e), at(0, y + e), 2 * e)


def label(sh, g, count, depth=None):
    """The printed lines for a pattern."""
    c, r = sh.c, sh.c.r
    pre = c.count.format(n=count) if count > 1 else ""
    dep = f" {c.thru}" if depth is None else c.depth.format(d=c.num(depth))
    if g.slot:
        w, ln = c.num(g.dia), c.num(g.slot[0])
        if g.how == "radius":
            return [f"{c.count.format(n=2 * count)}R{c.num(g.dia / 2)}", f"SLOT{dep}"]
        return [r.choice((f"{pre}SLOT {w} x {ln}{dep}", f"{pre}{w} x {ln} SLOT{dep}", f"{pre}SLOT {w} WIDE x {ln} LONG"))]
    if g.kind == "tapped":
        drill = f"{pre}{c.o}{c.num(g.dia)}{dep}"
        size = g.thread if c.sheet_inch else g.thread.replace("x", r.choice(("x", " x "))).replace(".", c.dec) + c.cls
        return [drill, size + (dep if depth is None else c.depth.format(d=c.num(g.tap)))]
    tol = ""
    if c.stacked and depth is None:
        hi = r.choice((0.1, 0.2, 0.05))
        return [f"{pre}{c.o}{c.num(g.dia)} +{hi:.2f}".replace(".", c.dec) if c.dec == "," else f"{pre}{c.o}{c.num(g.dia)} +{hi:.2f}", f"-0{c.dec}00", dep.strip()]
    lines = [f"{pre}{c.o}{c.num(g.dia)}{tol}{dep}"]
    if c.dual:
        lines.insert(0, f"[Ø{g.dia / 25.4:.3f}]")
    return lines


# ------------------------------------------------------------------------------------------------ what each type shows

def holes(sp, sh, view, g, at, r, depth=None):
    n = len(g.centres)
    pts = [at(a, b) for a, b in g.centres]
    rx, ry = g.reach
    for p in pts:
        sp.marks.append((view, p, max(rx, ry) if not g.slot else (rx, ry)))
        if g.kind == "tapped":
            big = float(re.match(r"M(\d+)", g.thread)[1]) if not sh.c.sheet_inch else {"10": .19, "1/4": .25, "5/16": .3125, "3/8": .375}[g.thread.split("-")[0]]
            sp.arcs.append((view, p, big / 2))
    if g.kind == "tapped" and depth is not None and not hasattr(g, "tap"):
        g.tap = max(1, math.floor(depth * 0.75)) if not sh.c.sheet_inch else max(0.125, math.floor(depth * 0.75 * 8) / 8)
    one = sh.c.per_hole and n <= 6 and not g.slot
    for p in (pts if one else [r.choice(pts)]):
        sp.calls.append((view, p, min(rx, ry), label(sh, g, 1 if one else n, depth)))


def slotplate(p, sh, r):
    L, W, T = p.size
    sp = Spec(["top", "front"] + (["side"] if r.random() < 0.35 else []), p.size)
    sp.d("top", "far", (0, 0, T), (L, 0, T), L)
    sp.d("top", "left", (0, 0, T), (0, W, T), W)
    sp.d("front", r.choice(("left", "right")), (0, 0, 0), (0, 0, T), T)
    near = r.choice(("near", "near", "far"))
    for g in p.groups:
        pattern(sp, "top", g, lambda a, b: (a, b, T), (L, W), near, "right", r)
        holes(sp, sh, "top", g, lambda a, b: (a, b, T), r)
    if p.R:
        k = p.R * (1 - math.sqrt(0.5) if p.arc else 0.5)
        n = sh.c.count.format(n=4)
        t = r.choice((f"{n}R{sh.c.num(p.R)}", f"R{sh.c.num(p.R)} TYP")) if p.arc else f"{n}{sh.c.num(p.R)} x 45°" if r.random() < 0.5 else f"{n}C{sh.c.num(p.R)}"
        sp.corner.append(("top", (L - k, W - k, T), t, 1, 1))
    return sp


def flange(p, sh, r):
    D, _, H = p.size
    R = D / 2
    sp = Spec(["top", "front"], ((-R, R), (-R, R), (0, H)))
    if r.random() < 0.7:
        sp.section = "front"
    sp.need_hidden = True
    c0 = lambda d, z: ((-d / 2, 0, z), (d / 2, 0, z))
    sp.d("front", "below", *c0(D, 0), D, True)
    sp.d("front", "right", (R, 0, 0), (R, 0, p.T), p.T)
    if p.hub:
        sp.d("front", "above", *c0(p.hub[0], H), p.hub[0], True)
        sp.d("front", "right", (R, 0, p.T), (R, 0, H), p.hub[1])
    if p.recess:
        sp.d("front", "below", *c0(p.recess[0], 0), p.recess[0], True)
        sp.d("front", "left", (-R, 0, 0), (-R, 0, p.recess[1]), p.recess[1])
    if r.random() < 0.6:
        sp.d("front", "above", *c0(p.bore, H), p.bore, True)
    else:
        sp.calls.append(("top", (0, 0, H), p.bore / 2, [f"{sh.c.o}{sh.c.num(p.bore)} {sh.c.thru}"]))
    sp.marks.append(("top", (0, 0, H), R))
    pts = [(p.pcd / 2 * math.cos(a), p.pcd / 2 * math.sin(a), p.T) for a in p.angles()]
    sp.marks += [("top", q, p.d / 2) for q in pts]
    sp.pcd = p.pcd
    c = sh.c
    pre = c.count.format(n=p.n)
    lines = [f"{pre}{c.o}{c.num(p.d)} {c.thru}"]
    if p.kind == "tapped":
        lines.append((p.thread if c.sheet_inch else p.thread.replace(".", c.dec) + c.cls) + f" {c.thru}")
    lines[-1] += r.choice((" EQ SP", " EQUALLY SPACED", ""))
    lines.append(r.choice(("ON PCD {}", "ON {} PCD", "ON {} B.C.")).format(f"{c.o}{c.num(p.pcd)}"))
    sp.calls.append(("top", max(pts, key=lambda q: q[0] * 0.6 + abs(q[1]) - (0 if q[0] > 0 else R)), p.d / 2, lines))
    if p.C:
        sp.corner.append(("front", (-R + p.C / 2, 0, p.C / 2), f"C{c.num(p.C)}" if r.random() < 0.5 else f"{c.num(p.C)} x 45°", -1, -1))
    return sp


def bushing(p, sh, r):
    L, D, _ = p.size
    R = D / 2
    sp = Spec(["front", "side"], ((0, L), (-R, R), (-R, R)))
    if r.random() < 0.75:
        sp.section = "front"
    sp.need_hidden = True
    dia = lambda x, d: ((x, 0, -d / 2), (x, 0, d / 2))
    x, n = 0, len(p.lens)
    ends = []
    for l in p.lens:
        ends.append((x, round(x + l, 4)))
        x = round(x + l, 4)
    if n > 1:
        for a, b in ends:
            sp.d("front", "below", (a, 0, -R), (b, 0, -R), round(b - a, 4))
    sp.d("front", "below", (0, 0, -R), (L, 0, -R), L)
    sp.d("front", "left", *dia(0, p.dias[0]), p.dias[0], True, free=True)
    if n > 1:
        sp.d("front", "right", *dia(L, p.dias[-1]), p.dias[-1], True, free=True)
    if n == 3:
        right = p.dias[1] > p.dias[2]
        sp.d("front", "right" if right else "left", *dia(ends[1][1] if right else ends[1][0], p.dias[1]), p.dias[1], True, free=True)
    side = "left" if not p.left else "right"
    sp.d("front", side, *dia(0 if side == "left" else L, p.bore), p.bore, True, free=True)
    if p.left:
        sp.d("front", "left", *dia(0, p.left[0]), p.left[0], True, free=True)
        sp.d("front", "above", (0, 0, R), (p.left[1], 0, R), p.left[1])
    if p.right:
        sp.d("front", "right", *dia(L, p.right[0]), p.right[0], True, free=True)
        sp.d("front", "above", (L - p.right[1], 0, R), (L, 0, R), p.right[1])
    if p.cross:
        x, d = p.cross
        sp.d("front", "above", (0, 0, R), (x, 0, R), x)
        sp.corner.append(("front", (x + d / 2 * 0.7, 0, d / 2 * 0.7), f"{sh.c.o}{sh.c.num(d)} {sh.c.thru}", 1, 1))
        sp.marks.append(("front", (x, 0, 0), d / 2))
    if p.C:
        t = f"{sh.c.count.format(n=2)}" + (f"C{sh.c.num(p.C)}" if r.random() < 0.5 else f"{sh.c.num(p.C)} x 45°")
        sp.corner.append(("front", (p.C / 2, 0, -p.dias[0] / 2 + p.C / 2), t, -1, -1))
    sp.marks.append(("side", (0, 0, 0), R))
    sp.axes.append(("front", 1, 0))
    return sp


def angle(p, sh, r):
    L, W, H = p.size
    two = p.walls == 2
    sp = Spec(["top", "front", "side"], p.size)
    sp.symbol = True
    sp.d("front", "below", (0, 0, 0), (L, 0, 0), L)
    sp.d("front", "left", (0, 0, 0), (0, 0, H), H)
    sp.d("front", "left" if two else "right", (0 if two else L, 0, 0), (0 if two else L, 0, p.T), p.T)
    sp.d("front", "above", (0, 0, H), (p.S, 0, H), p.S, pre=sh.c.count.format(n=2) if two else "")
    if r.random() < 0.6:
        sp.d("top", "left", (0, 0, H), (0, W, H), W)
    else:
        sp.d("side", "below", (0, 0, 0), (0, W, 0), W)
    if p.rib:
        t, a, b = p.rib
        sp.d("front", "below", (p.S, 0, 0), (p.S + a, 0, 0), a)
        sp.d("front", "right", (L, 0, p.T), (L, 0, p.T + b), b)
        sp.d("side", "below", (0, W / 2 - t / 2, 0), (0, W / 2 + t / 2, 0), t)
        sp.axes.append(("side", 0, W / 2))
    if p.base:
        pattern(sp, "top", p.base, lambda a, b: (a, b, H), (L, W), r.choice(("near", "far")), "right", r)
        holes(sp, sh, "top", p.base, lambda a, b: (a, b, p.T), r)
    if p.wall:
        pattern(sp, "side", p.wall, lambda a, b: (0, a, b), (W, H), r.choice(("above", "below")), "right", r)
        holes(sp, sh, "side", p.wall, lambda a, b: (0, a, b), r)
    return sp


def step(p, sh, r):
    L, W, H = p.size
    sp = Spec(["top", "front"] + (["side"] if r.random() < 0.5 else []), p.size)
    sp.d("front", "below", (0, 0, 0), (L, 0, 0), L)
    sp.d("front", "left", (0, 0, 0), (0, 0, H), H)
    sp.d("front", "above", (0, 0, H), (p.a, 0, H), p.a)
    if p.groove:
        sp.d("front", "above", (p.a, 0, H), (p.a + p.w, 0, H), p.w)
        sp.d("front", "right", (L, 0, H - p.d), (L, 0, H), p.d)
    else:
        sp.d("front", "right", (L, 0, 0), (L, 0, p.h), p.h)
    sp.d("top", "left", (0, 0, H), (0, W, H), W)
    for g, top, dep in p.deep:
        pattern(sp, "top", g, lambda a, b: (a, b, H), (L, W), "far" if r.random() < 0.4 else "near", "right", r)
        holes(sp, sh, "top", g, lambda a, b: (a, b, top), r, dep)
    return sp


def outer(thread):
    """Outer diameter of a thread, in the unit of its sheet."""
    m = re.match(r"M(\d+)", thread)
    return float(m[1]) if m else {"10": .19, "1/4": .25}[thread.split("-")[0]]


def hub(p, sh, r):
    c, R, H = sh.c, p.D / 2, p.H
    sp = Spec(["top", "front"], ((-R, R), (-R, R), (0, H)))
    sp.symbol = bool(p.screw)
    if not p.screw and r.random() < 0.4:
        sp.section = "front"
    sp.need_hidden = r.random() < 0.7
    if r.random() < 0.65:  # the diameter written across the circle
        sp.diag.append(("top", p.D))
    else:
        sp.d("front", "below", (-R, 0, 0), (R, 0, 0), p.D, True)
    sp.d("front", "right", (R, 0, 0), (R, 0, p.T), p.T)
    if p.hub:
        sp.d("front", "above", (-p.hub[0] / 2, 0, H), (p.hub[0] / 2, 0, H), p.hub[0], True)
        sp.d("front", "right", (R, 0, p.T), (R, 0, H), p.hub[1])
    fit = r.choice(("", "", " H7", " H7/g6")) if not c.sheet_inch else ""
    sp.calls.append(("top", (0, 0, H), p.bore / 2, [f"{c.o}{c.num(p.bore)}{fit} {c.thru}"]))
    sp.marks.append(("top", (0, 0, H), R))
    if p.holes:
        kind, d, thread, a, b, how = p.holes
        pts = [(x, y, p.T) for x, y in p.spots()]
        sp.marks += [("top", q, d / 2) for q in pts]
        lines = [f"{c.count.format(n=p.n)}{c.o}{c.num(d)} {c.thru}"]
        if thread:
            sp.arcs += [("top", q, outer(thread) / 2) for q in pts]
            lines.append((thread if c.sheet_inch else thread.replace(".", c.dec) + c.cls) + f" {c.thru}")
        if kind == "pcd":
            sp.pcd = a
            lines.append(r.choice(("ON PCD {}", "ON {} PCD", "ON {} B.C.")).format(f"{c.o}{c.num(a)}"))
        else:
            sh_, sv = r.choice(("near", "far")), r.choice(("left", "left", "right"))
            if a == b and r.random() < 0.5:  # the distance from the centre as well, along the diagonal
                sv, sp.slant = "left", (a, round(math.hypot(a, a), 3 if c.sheet_inch else 2), r.random() < 0.6)
            if how == "half":
                for s in (-1, 1):
                    sp.d("top", sh_, (0, 0, H), (s * a, 0, H), a), sp.d("top", sv, (0, 0, H), (0, s * b, H), b)
            else:
                sp.d("top", sh_, (-a, 0, H), (a, 0, H), round(2 * a, 4)), sp.d("top", sv, (0, -b, H), (0, b, H), round(2 * b, 4))
        sp.calls.append(("top", r.choice([q for q in pts if q[0] > -1e-6]), d / 2, lines))
    if p.screw:
        d, thread, z, rad, deep = p.screw
        dep = (lambda v: c.depth.format(d=c.num(v)))(deep) if deep else ""
        name = thread if c.sheet_inch else thread.replace(".", c.dec) + c.cls
        tail = r.choice((" TO BORE", " THRU TO BORE")) if not deep else dep
        sp.calls.append(("front", (0, -rad, z), d / 2, [f"{c.o}{c.num(d)}{tail}", name + tail]))
        sp.marks.append(("front", (0, -rad, z), d / 2))
        sp.arcs.append(("front", (0, -rad, z), outer(thread) / 2))
        sp.d("front", "right" if r.random() < 0.6 else "left", (R, 0, 0), (R, 0, z), z)
    return sp


SPEC = {"slotplate": slotplate, "flange": flange, "bushing": bushing, "angle": angle, "ubracket": angle, "step": step, "hub": hub}


# ------------------------------------------------------------------------------------------------ the engine

def stack(iv):
    """Row of each interval: shorter ones closer to the part, and a longer one outside everything it covers."""
    rows = {}
    for k in sorted(range(len(iv)), key=lambda k: (round(iv[k][1] - iv[k][0], 6), k)):
        a, b = iv[k]
        rows[k] = 1 + max([rows[j] for j in rows if iv[j][0] < b - 1e-6 and iv[j][1] > a + 1e-6], default=-1)
    return [rows[k] for k in range(len(iv))]


def draw(p, solid, projection, c):
    """Returns (sheet, scale, bounding points), or None if the sheet would not be readable."""
    r, k, first = c.r, p.u.k, projection == "first"
    flipped = first and MIRRORED_FIRST
    sh = Sheet4(c)
    sp = SPEC[p.family](p, sh, r)
    if sp.symbol and c.projection == "none":
        c.projection = "symbol"
    if sp.need_hidden and not sp.section:
        c.hidden = True
    bx = sp.box if isinstance(sp.box[0], tuple) else tuple((0, v) for v in sp.box)
    box = [(x * k, y * k, z * k) for x in bx[0] for y in bx[1] for z in bx[2]]
    eye = {"front": View4((0, -1, 0), (1, 0, 0)), "top": View4((0, 0, 1), (1, 0, 0), flip=flipped),
           "side": View4((-1, 0, 0), (0, -1, 0)) if first else View4((1, 0, 0), (0, 1, 0))}
    flat = {v: Placed(eye[v], box, 0, 0, 1) for v in sp.views}  # scale 1 at the origin, to measure

    sides = {}  # (view, side) -> dimensions
    seen = set()
    for view, side, a, b, v, dia, pre, free in sp.dims:
        if view not in sp.views:
            continue
        side = {"near": "above" if flipped else "below", "far": "below" if flipped else "above"}.get(side, side)
        a, b = (flat[view](tuple(q * k for q in t)) for t in (a, b))
        ax = 0 if side in ("above", "below") else 1
        lo, hi = sorted((a[ax], b[ax]))
        key = (view, side, round(lo, 3), round(hi, 3))
        if hi - lo < 1e-6 or key in seen:
            continue
        seen.add(key)
        sides.setdefault((view, side), []).append((lo, hi, v, dia, pre, a if free else None))
    sp_row, base = (10.6 if c.dual else 7.4), 7
    place = {q: stack([t[:2] for t in lst]) for q, lst in sides.items()}
    room = {(v, s): (base + sp_row * (max(place[(v, s)]) + 1) if (v, s) in place else 5) for v in sp.views for s in ("above", "below", "left", "right")}
    for view, _, _, sx, sy in sp.corner:
        room[(view, "above" if sy > 0 else "below")] += 9
    if sp.section:
        room[("front", "below")] += 8
    if sp.slant:
        room[("top", "right")] += 20
        room[("top", "below")] += 8
    wide = lambda ls: max(len(t) for t in ls) * c.fs * 0.2 + 8
    col = {}  # labels: (view, left?) -> list
    for view, q, rad, lines in sp.calls:
        x, _ = flat[view](tuple(t * k for t in q))
        lhs = view == "top" and c.sides == "both" and x < flat[view].w / 2
        col.setdefault((view, lhs), []).append((q, rad, lines))
    lw = {q: max(wide(t[2]) for t in v) for q, v in col.items()}

    one, two = [v for v in ("top", "front") if v in sp.views], [v for v in ("side",) if v in sp.views]
    ml = max(room[(v, "left")] + lw.get((v, True), 0) for v in one)
    mr = max(room[(v, "right")] for v in one)
    w1, h = max(flat[v].w for v in one), {v: flat[v].h for v in sp.views}
    fixed = ml + mr + (room[("side", "left")] + room[("side", "right")] + lw.get(("side", False), 0) if two else max(lw.get(("top", False), 0), lw.get(("front", False), 0)))
    w2 = flat["side"].w if two else 0
    W, H = AREA[2] - AREA[0], AREA[3] - AREA[1]
    if two and "top" in one:  # labels of the plan view need room above or below the side view only if they are wider than it
        fixed = max(fixed, ml + mr + lw.get(("top", False), 0) - w2 * 0.6)
    lower, upper = ("top", "front") if first else ("front", "top")
    if len(one) == 2:
        vfix = room[(lower, "below")] + room[(lower, "above")] + room[(upper, "below")] + room[(upper, "above")]
        vsum = h[lower] + h[upper]
    else:
        vfix, vsum = max(room[(v, "below")] for v in sp.views) + max(room[(v, "above")] for v in sp.views), max(h.values())
    s = min((W - fixed) / (w1 + w2), (H - vfix) / vsum, 6)
    if s <= 0 or s * min(w1, vsum) < 18:
        return None
    s *= r.uniform(0.82, 1)
    free_x, free_y = W - fixed - s * (w1 + w2), H - vfix - s * vsum
    ox, oy = AREA[0] + ml + r.uniform(0, 0.7) * free_x, r.uniform(0, 0.8) * free_y + AREA[1]
    pl = {}
    if len(one) == 2:
        pl[lower] = Placed(eye[lower], box, ox, oy + room[(lower, "below")], s)
        pl[upper] = Placed(eye[upper], box, ox, pl[lower].oy + pl[lower].h + room[(lower, "above")] + room[(upper, "below")], s)
    else:
        pl["front"] = Placed(eye["front"], box, ox, oy + max(room[(v, "below")] for v in sp.views), s)
    if two:
        pl["side"] = Placed(eye["side"], box, ox + w1 * s + mr + room[("side", "left")], pl["front"].oy, s)
    at = lambda view, q: pl[view](tuple(t * k for t in q))
    tol = lambda: r.choice((" ±0.05", " ±0.1", " ±0.2")).replace(".", c.dec) if not c.sheet_inch and r.random() < 0.18 else ""

    # everything with text comes first: a sheet that is not readable is refused before the slow part
    for (view, side), lst in sides.items():
        q = pl[view]
        for (lo, hi, v, dia, pre, start), row in zip(lst, place[(view, side)]):
            off, text = base + sp_row * row, sh.size(v, dia, tol(), pre)
            if side in ("above", "below"):
                y = q.oy + q.h if side == "above" else q.oy
                sh.hd(q.ox + lo * s, q.ox + hi * s, y, y + (off if side == "above" else -off - 2.5), text)
            else:
                x = q.ox + q.w if side == "right" else q.ox
                x0 = q.ox + start[0] * s if start else x
                sh.vd(q.oy + lo * s, q.oy + hi * s, x0, x + (off + 2 if side == "right" else -off), text)
    slots = {}
    for view, q, rad in sp.marks:
        if isinstance(rad, tuple) and view in pl:
            x, y = at(view, q)
            slots[(view, round(x, 3), round(y, 3))] = (max(rad[0] - rad[1], 0), max(rad[1] - rad[0], 0))
    for (view, lhs), lst in col.items():
        q = pl[view]
        size = [len(t[2]) * c.fs * 0.43 for t in lst]
        pts = [at(view, t[0]) for t in lst]
        ys = v3._stack([y + r.uniform(-4, 9) for _, y in pts], size, max(66, q.oy - 6), min(289, q.oy + q.h + 12))
        if ys is None:
            return None
        tx = q.ox - room[(view, "left")] - 3 if lhs else q.ox + q.w + room[(view, "right")] + 3
        for (_, rad, lines), (x, y), ty in zip(lst, pts, ys):
            g = slots.get((view, round(x, 3), round(y, 3)))
            if g:  # touch the round end of the slot that is nearest to the label
                ex, ey = g[0] * k * s, g[1] * k * s
                x, y = x + math.copysign(ex, tx - x), y + math.copysign(ey, ty - y)
            d, rr = math.hypot(tx - x, ty - y) or 1, rad * k * s
            sh.leader(x + rr * (tx - x) / d, y + rr * (ty - y) / d, tx, ty, "\n".join(lines), raw=True)
    for view, q, text, sx, sy in sp.corner:
        x, y = at(view, q)
        if view == "top" and flipped:
            sy = -sy
            y = at(view, q)[1]
        top = pl[view].oy + pl[view].h if sy > 0 else pl[view].oy
        ty = top + sy * r.uniform(5, 8)
        sh.leader(x, y, x + sx * (abs(ty - y) * r.uniform(0.35, 0.7) + 3), ty, text, raw=True)
    for view, dia in sp.diag:
        x, y = at(view, (0, 0, 0))
        t, rad = math.radians(r.choice((20, 35, 50, 160, 145, 130, 200, 215)) + r.uniform(-8, 8)), dia / 2 * k * s
        cx, cy, far = math.cos(t), math.sin(t), rad + r.uniform(9, 16)
        sh._arrow((x + rad * cx, y + rad * cy), (x + far * cx, y + far * cy), "-|>")
        if r.random() < 0.6:  # the line runs through to the other side
            sh._arrow((x - rad * cx, y - rad * cy), (x, y), "-|>")
            sh.thin([x, x + rad * cx], [y, y + rad * cy])
        text, side = sh.size(dia, True), 1 if cx > 0 else -1
        sh.thin([x + far * cx, x + far * cx + 3 * side], [y + far * cy] * 2)
        sh._text(x + far * cx + 3.8 * side, y + far * cy, text, ha="left" if side > 0 else "right", va="center")
        sh.dims.extend(text.split("\n"))
    if sp.slant:
        a, dist, angle = sp.slant
        (x, y), rad, d, e = at("top", (0, 0, 0)), pl["top"].w / 2, sp.slant[0] * math.sqrt(2) * k * s, math.sqrt(0.5)
        # u points to the hole on the upper right, v away from the part to the lower right
        far = max(rad + 6, math.sqrt(2) * (rad + 7) - d / 2)
        pt = lambda i, j: (x + e * (i + j), y + e * (i - j))
        for i, start in ((0, 1.5), (d, outer(p.holes[2]) / 2 * k * s + 1 if p.holes[2] else p.holes[1] / 2 * k * s + 1)):
            (x1, y1), (x2, y2) = pt(i, start), pt(i, far + 1.5)
            sh.thin([x1, x2], [y1, y2])
        text = sh.size(dist)
        if d < 7:
            sh._arrow(pt(0, far), pt(-4, far), "-|>"), sh._arrow(pt(d, far), pt(d + 4, far), "-|>")
        else:
            sh._arrow(pt(0, far), pt(d, far))
        tx, ty = pt(d / 2, far + (3.2 if c.dual else 1.9))
        sh._text(tx, ty, text, ha="center", va="center", rotation=45, rotation_mode="anchor")
        sh.dims.extend(text.split("\n"))
        if angle:
            ra = (rad + 6) / math.cos(math.pi / 8)
            t = np.linspace(0, math.pi / 4, 40)
            sh.thin([x + rad + 1, x + ra + 2], [y, y]), sh.thin([x + e * (d + 2), x + e * (ra + 2)], [y + e * (d + 2), y + e * (ra + 2)])
            sh.thin(x + ra * np.cos(t), y + ra * np.sin(t))
            for q, w in ((0, 0.12), (math.pi / 4, -0.12)):
                sh._arrow((x + ra * math.cos(q), y + ra * math.sin(q)), (x + ra * math.cos(q + w), y + ra * math.sin(q + w)), "-|>")
            sh._text(x + ra * math.cos(math.pi / 8) + 1, y + ra * math.sin(math.pi / 8), r.choice(("45°", "45°", "45.00°", "45,0°" if c.dec == "," else "45.0°")), ha="left", va="center")
    if sp.section:
        q = pl["front"]
        sh._text(q.ox + q.w / 2, q.oy - room[("front", "below")] + 2, r.choice(("SECTION A-A", "A-A", "SECTION A - A")), ha="center", va="center", size=c.fs * 1.15)
        other = "top" if "top" in pl else "side"
        t = pl[other]
        if other == "top":
            y, ends = at("top", (0, 0, 0))[1], (t.ox - 4, t.ox + t.w + 4)
            sh.thin(ends, (y, y), True)
            for x in ends:
                sh._text(x + (-2 if x < t.ox else 2), y, "A", ha="center", va="center", size=c.fs * 1.2)
        else:
            x, ends = at("side", (0, 0, 0))[0], (t.oy - 4, t.oy + t.h + 4)
            sh.thin((x, x), ends, True)
            for y in ends:
                sh._text(x, y + (-2.4 if y < t.oy else 2.4), "A", ha="center", va="center", size=c.fs * 1.2)
    sh.placed, sh.sp = pl, sp

    def finish(solid):
        """The geometry, drawn under the texts."""
        w = cq.Workplane(obj=solid)
        for view, q in pl.items():
            if sp.section == view:
                b = solid.BoundingBox()
                half = solid.intersect(cq.Solid.makeBox(b.xlen + 2, b.ylen, b.zlen + 2, cq.Vector(b.xmin - 1, 0, b.zmin - 1)))
                sh.view(q, cq.Workplane(obj=half), False)
                sh.hatch(q, half, 0)
            else:
                sh.view(q, w)
        for view, q, rad in sp.marks:
            if view in pl:
                x, y = at(view, q)
                if isinstance(rad, tuple):
                    ex, ey = rad[0] * k * s + 1.5, rad[1] * k * s + 1.5
                    if view == "side":
                        ex, ey = rad[0] * k * s + 1.5, rad[1] * k * s + 1.5
                    sh.thin([x - ex, x + ex], [y, y], True), sh.thin([x, x], [y - ey, y + ey], True)
                else:
                    sh.centre_mark(x, y, rad * k * s)
        for view, q, rad in sp.arcs:
            sh.arc(*at(view, q), rad * k * s)
        if sp.pcd:
            x, y = at("top", (0, 0, 0))
            t = np.linspace(0, 2 * np.pi, 120)
            sh.thin(x + sp.pcd / 2 * k * s * np.cos(t), y + sp.pcd / 2 * k * s * np.sin(t), True)
        for view, ax, v in sp.axes:
            if view not in pl:
                continue
            q = pl[view]
            pt = {"top": ((v, 0, 0), (0, v, 0)), "front": ((v, 0, 0), (0, 0, v)), "side": ((0, v, 0), (0, 0, v))}[view][ax]
            x, y = at(view, pt)
            sh.thin(*(([x, x], [q.oy - 4, q.oy + q.h + 4]) if ax == 0 else ([q.ox - 4, q.ox + q.w + 4], [y, y])), True)
        return sh
    sh.finish = finish
    return sh, s, box


def covers(sh):
    """True if a text lies on one of the views."""
    sh.fig.canvas.draw()
    rd, inv = sh.fig.canvas.get_renderer(), sh.ax.transData.inverted()
    for t in sh.ax.texts:
        if not t.get_text().strip():
            continue
        (x0, y0), (x1, y1) = inv.transform(t.get_window_extent(rd).get_points())
        for q in sh.placed.values():
            if x0 < q.ox + q.w - 0.3 and x1 > q.ox + 0.3 and y0 < q.oy + q.h - 0.3 and y1 > q.oy + 0.3:
                return True
    return False


NUM = re.compile(r"\d*[.,]?\d+")


def printed(sh):
    """Every number that can be read off the sheet."""
    out = set()
    for t in sh.dims + sh.callouts:
        if t.startswith("["):
            continue
        out |= {round(float(x.replace(",", ".")), 4) for x in NUM.findall(t)}
    return out


def unread(p, code, sh):
    """Numbers in the program that are not printed (besides 0, 2 for halves, counts, angles and the inch factor)."""
    have = printed(sh)
    body = code.split("\n", 2)[2] if p.u.inch else code.split("\n", 1)[1]
    body = re.sub(r"range\(\d+\)|360|, 90\)|, 0\)|100, both|\((i|j) - [\d.]+\)", "", body)
    return sorted({float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", body)} - have - {0.0, 2.0})


def scan(img, c):
    """The five kinds of copies of v3, with the kind chosen before drawing so that the sheet suits it."""
    r, mode = c.r, c.scan
    if mode == "clean":
        return img
    bg = img.getpixel((2, 2))
    if mode in ("light", "heavy"):
        a, b = (0.6, 0.5) if mode == "light" else (1.4, 0.7)
        img = img.rotate(r.uniform(-a, a), resample=Image.BICUBIC, fillcolor=bg).filter(ImageFilter.GaussianBlur(r.uniform(0.2, b)))
        x = np.asarray(img).astype(float)
        g = np.random.default_rng(r.randrange(2**32))
        x = x * (1 - r.uniform(0, 0.12) * np.linspace(0, 1, x.shape[1])[None, :, None]) + g.normal(0, r.uniform(1, 3 if mode == "light" else 7), x.shape[:2])[..., None]
        img = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    elif mode == "low":
        k = r.uniform(0.74, 0.88)
        img = img.resize((int(img.width * k), int(img.height * k)), Image.BILINEAR).resize(img.size, Image.BILINEAR)
    else:
        t = r.randint(185, 220)
        img = img.convert("L").point(lambda v: 255 if v > t else 0).convert("RGB")
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=r.randint(55, 88))
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
