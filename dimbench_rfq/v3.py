"""DimBench-RFQ generator v3: the same parts and questions, drawn with the conventions real sheets use.

Runs 1 and 2 trained on one tidy sheet style, and the gain reached real drawings only through hole tables
(RESULTS_REAL.md). v3 draws what those real sheets had and the earlier generator never did:

  callouts     one leader per hole, on both sides of the view; tap-drill line above the thread; depth and counterbore
               symbols; threads without pitch, inch threads; stacked tolerances; GB-style Chinese; depth left out
  not callouts radii, surface-finish marks, tolerance frames and dense or ordinate dimensions near the callouts
  dimensions   ordinate, fixed decimals, decimal commas, inch values in brackets, thin grey lines
  sheet        three title-block layouts, absent fields, zone borders, isometric view, fonts, scans
  projection   not shown on some sheets, and then the answer is null

Answer keys follow the printed sheet and the labelling rules of real/oshw and real/oshw2: one string per printed line,
thread as printed (M8 if no pitch is shown), depth null if it is not given. The bilingual DIN sheet and the flange family
stay out, so `outrfq/hard` still holds an unseen layout and family; its scan noise is no longer unseen.

Nothing here changes the earlier splits: tasks.py and its seeds are untouched.
"""
import io
import json
import logging
import math
import random

import cadquery as cq
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

from . import sheet as S
from .parts import _cut_holes, build, envelope, hole_table, profile, sample
from .questions import DRAW, Q, TAIL
from .sheet import A3, AREA, Placed, Sheet, View, fmt
from .tasks import STAGE

SEED = {"train": 41_000_000, "test": 42_000_000}
WEIGHTS = {"read_title": 2, "read_dims": 1, "read_callouts": 3, "extract_holes": 2, "extract_envelope": 2,
           "extract_profile": 1}
DEPTH_NOTE = " Use null for depth if the drawing does not give it."  # the sentence real set 2 uses
INCH = {"M4": "8-32", "M5": "10-24", "M6": "1/4-20", "M8": "5/16-18", "M10": "3/8-16"}
# macOS PT Sans and Helvetica are left out: matplotlib misplaces or fails on some of their glyphs.
FONTS = ["DejaVu Sans", "Arial", "Arial", "Arial", "Arial Narrow", "Tahoma", "Verdana", "Courier New", "Trebuchet MS",
         "Microsoft Sans Serif"]
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


class Conv:
    """The drafting conventions of one sheet."""

    def __init__(self, r, kind):
        self.r, self.kind = r, kind
        dims = kind == "read_dims"
        self.font = r.choice(FONTS)
        self.fs = r.uniform(5.6, 7.6)
        self.grey = r.choice(("k", "k", "#444444", "#777777", "#8a8a8a"))
        self.edge_lw = r.uniform(0.6, 1.2)
        self.hidden = r.random() < 0.6
        self.dec = "," if r.random() < 0.12 else "."
        self.places = r.choice((None, None, None, 1, 2, 2))
        self.dual = not dims and r.random() < 0.18
        self.ordinate = not dims and r.random() < 0.35
        self.zh = r.random() < 0.10
        self.o = r.choice(("Ø", "Ø", "Ø "))
        self.count = r.choice(("{n}X ", "{n}x ", "{n} x ", "{n} X ", "({n}X) ")) if not self.zh else r.choice(("{n}-", "{n} x "))
        self.thru = r.choice(("THRU", "THRU ALL", "THROUGH", "THRU")) if not self.zh else r.choice(("完全贯穿", "贯穿"))
        self.depth = r.choice((" ↧ {d}", " ↧{d}", " x {d} DEEP", " DEPTH {d}", " {d} DP")) if not self.zh else r.choice((" ↧ {d}", " 深{d}"))
        self.sym = "↧" in self.depth
        self.cls = r.choice(("-6H", " - 6H", " 6H", ""))
        self.pitch = r.random() < 0.65
        self.inch = not self.zh and not self.dual and r.random() < 0.10
        self.tapdrill = r.random() < 0.40
        self.per_hole = r.random() < 0.45
        self.no_depth = r.random() < 0.12
        self.stacked = r.random() < 0.15
        self.sides = r.choice(("right", "both", "both"))
        self.border = r.choice(("zones", "zones", "plain", "none"))
        self.layout = r.choice(("grid", "minimal", "strip"))
        self.projection = r.choice(("symbol", "text", "none", "none"))
        self.iso = r.random() < 0.6
        self.round = not dims and r.random() < 0.5           # corner radii instead of chamfers
        self.marks = r.random() < 0.4 and kind != "read_title"  # finish marks, tolerance frames
        self.drop_overall = kind in ("extract_envelope", "extract_profile") and r.random() < 0.3
        self.paper = r.choice(("white", "white", "white", "#fbfaf5", "#f4f1e6"))

    def num(self, v, places=None):
        """A size as printed. Fixed decimals only if they do not round the value."""
        p = self.places if places is None else places
        s = fmt(v)
        if p is not None and abs(round(v, p) - v) < 1e-9:
            s = f"{v:.{p}f}"
        return s.replace(".", self.dec)

    def dim(self, text):
        """Restyle a dimension string such as "Ø30 h6" or "80 ±0.1" from the shared layouts."""
        pre, body = ("Ø", text[1:]) if text.startswith("Ø") else ("", text)
        val, _, tol = body.partition(" ")
        v = float(val)
        out = (self.o if pre else "") + self.num(v) + (f" {tol.replace('.', self.dec)}" if tol else "")
        return f"[{pre}{v / 25.4:.3f}]\n{out}" if self.dual else out

    def hole(self, g, count=None):
        """(printed lines, changes to the answer-key record) for a hole group."""
        n = len(g.centres) if count is None else count
        pre = self.count.format(n=n) if n > 1 else ""
        n_, rec = self.num, {}
        bare = self.no_depth

        def dep(d):
            return "" if bare else (f" {self.thru}" if d is None else self.depth.format(d=n_(d)))
        if bare:
            rec["depth"] = None
        if g.kind == "tapped":
            size, pitch = g.thread.split("x")
            if self.inch and size in INCH:
                name = rec["thread"] = INCH[size]
                cls = ""
            elif self.pitch:
                name, cls = f"{size}{self.r.choice(('x', 'x', ' x '))}{pitch}".replace(".", self.dec), self.cls
            else:
                name, cls, rec["thread"] = size, self.cls, size
            body = f"{name}{cls}{dep(g.thread_depth)}"
            if self.tapdrill and not self.inch:
                return [f"{pre}{self.o}{n_(g.dia)}{dep(g.depth)}", body], rec
            return [pre + body], rec
        fit = f" {g.fit}" if g.fit else ""
        head = f"{pre}{self.o}{n_(g.dia)}"
        if self.stacked and not fit and g.kind == "plain":
            hi = self.r.choice((0.1, 0.2, 0.05))
            lines = [f"{head} +{hi:.2f}".replace(".", self.dec) if self.dec == "," else f"{head} +{hi:.2f}", f"-0{self.dec}00"]
            return lines + ([dep(g.depth).strip()] if dep(g.depth) else []), rec
        lines = [head + fit + dep(g.depth)]
        if self.dual and g.kind == "plain" and not dep(g.depth) and not fit:
            lines.insert(0, f"[{g.dia / 25.4:.3f}]")
        if g.kind == "cbore":
            cd, cp = n_(g.cbore[0]), n_(g.cbore[1])
            lines.append(f"⌴ {self.o}{cd} ↧ {cp}" if self.sym else f"CBORE {self.o}{cd} x {cp} DEEP")
        if g.kind == "csink":
            lines.append(f"⌵ {self.o}{n_(g.csink)} X 90°" if self.sym else f"CSK {self.o}{n_(g.csink)} x 90°")
        return lines, rec


class Sheet3(Sheet):
    """Sheet with the conventions of a Conv. Records what it prints, as Sheet does."""

    def __init__(self, conv):
        self.c = conv
        super().__init__("std")
        self.font = [conv.font, "DejaVu Sans", "Hiragino Sans GB", "Arial Unicode MS"]
        self.fig.patch.set_facecolor(conv.paper)
        self.ax.patches[0].remove()
        self.drop = None
        if conv.border != "none":
            m = 14 if conv.border == "zones" else 8
            self.ax.add_patch(plt.Rectangle((m, 8), A3[0] - 2 * m, A3[1] - 16, fill=False, lw=0.8, ec=conv.grey))
        if conv.border == "zones":
            nx = conv.r.choice((2, 4, 6, 8))
            for i in range(nx):
                x = 14 + (A3[0] - 28) * (i + 0.5) / nx
                for y in (4, A3[1] - 4):
                    self.ax.text(x, y, str(nx - i), fontsize=7, ha="center", va="center", family=self.font)
            ny = max(2, nx // 2)
            for i in range(ny):
                y = 8 + (A3[1] - 16) * (i + 0.5) / ny
                for x in (7, A3[0] - 7):
                    self.ax.text(x, y, chr(65 + i), fontsize=7, ha="center", va="center", family=self.font)

    def view(self, placed, solid, hidden_lines=True):
        n = len(self.ax.lines)
        super().view(placed, solid, hidden_lines and self.c.hidden)
        for ln in self.ax.lines[n:]:
            ln.set_linewidth(ln.get_linewidth() * self.c.edge_lw)

    def thin(self, xs, ys, dashdot=False):
        self.ax.plot(xs, ys, color=self.c.grey, lw=0.35, ls=(0, (8, 2, 1.5, 2)) if dashdot else "-")

    def _text(self, x, y, s, **kw):
        kw.setdefault("size", self.c.fs)
        kw.setdefault("color", "k" if self.c.grey == "k" else "#333333")
        t = self.ax.text(x, y, s, fontsize=kw.pop("size"), family=self.font, linespacing=kw.pop("linespacing", 1.15),
                         zorder=6, bbox=dict(fc=self.fig.get_facecolor(), ec="none", pad=0.2), **kw)
        return t

    def _arrow(self, a, b, style="<|-|>"):
        self.ax.annotate("", a, b, arrowprops=dict(arrowstyle=style, lw=0.4, color=self.c.grey, mutation_scale=5,
                                                  shrinkA=0, shrinkB=0))

    def hdim(self, x1, x2, y, ydim, text):
        if text == self.drop:
            return
        sgn, text = (1 if ydim > y else -1), self.c.dim(text)
        for x in (x1, x2):
            self.thin([x, x], [y + sgn * 1.2, ydim + sgn * 1.5])
        if abs(x2 - x1) < 6:  # too narrow for arrows inside: arrows from outside, value on a jogged line to the side
            lo, hi = min(x1, x2), max(x1, x2)
            self._arrow((lo, ydim), (lo - 4, ydim), "-|>"), self._arrow((hi, ydim), (hi + 4, ydim), "-|>")
            self._text(hi + 4.6, ydim, text, ha="left", va="center")
        else:
            self._arrow((x1, ydim), (x2, ydim))
            self._text((x1 + x2) / 2, ydim + 0.7, text, ha="center", va="bottom")
        self.dims.extend(text.split("\n"))

    def vdim(self, y1, y2, x, xdim, text, side=None):
        sgn, text = (1 if xdim > x else -1), self.c.dim(text)
        if abs(xdim - x) > 0.1:
            for y in (y1, y2):
                self.thin([x + sgn * 1.2, xdim + sgn * 1.5], [y, y])
        self._arrow((xdim, y1), (xdim, y2))
        self._text(xdim - 0.7, (y1 + y2) / 2, text, ha="right", va="center", rotation=90)
        self.dims.extend(text.split("\n"))

    def leader(self, x, y, tx, ty, text, raw=False):
        """Shared layouts pass plain strings (shafts); restyle them unless raw."""
        c = self.c
        if not raw:
            text = text.replace("Ø", c.o).replace("THRU", c.thru).replace(".", c.dec)
        side = 1 if tx >= x else -1
        self._arrow((x, y), (tx, ty), "-|>")
        self.ax.plot([tx, tx + 3 * side], [ty, ty], color=c.grey, lw=0.4)
        self._text(tx + 3.8 * side, ty, text, ha="left" if side > 0 else "right", va="center")
        self.callouts.extend(text.split("\n"))

    def ordinate(self, vals, horizontal, edge, at):
        """Ordinate dimensions from a 0 datum: [(sheet position, value)]. They end in text, with no dimension line."""
        last = -1e9
        for pos, v in sorted(vals):
            p = max(pos, last + 4.2)
            last = p
            sgn = 1 if at > edge else -1
            xs, ys = [pos, pos, p, p], [edge + sgn, edge + (at - edge) * 0.4, edge + (at - edge) * 0.7, at]
            self.thin(*((xs, ys) if horizontal else (ys, xs)))
            kw = dict(rotation=90, ha="center", va="bottom" if sgn > 0 else "top") if horizontal else \
                dict(ha="left" if sgn > 0 else "right", va="center")
            q = at + sgn * 0.8
            self._text(*((p, q) if horizontal else (q, p)), self.c.num(v), **kw)

    def finish_mark(self, x, y, ra):
        self.ax.plot([x - 2, x, x + 4, x + 9], [y + 3.4, y, y + 6.6, y + 6.6], color="k", lw=0.5)
        self.ax.plot([x - 2, x + 2], [y + 3.4, y + 3.4], color="k", lw=0.5)
        self.ax.text(x + 4.6, y + 4.2, ra, fontsize=self.c.fs * 0.85, family=self.font, ha="left", va="center")

    def frame(self, x, y, tx, ty, cells):
        """A feature control frame on a leader. Not a hole, thread, groove or chamfer callout."""
        self._arrow((x, y), (tx, ty), "-|>")
        for k, s in enumerate(cells):
            w = 7 if k != 1 else 11
            self.ax.add_patch(plt.Rectangle((tx, ty - 2.6), w, 5.2, fill=False, lw=0.5))
            self.ax.text(tx + w / 2, ty, s, fontsize=self.c.fs * 0.9, family=["DejaVu Sans"], ha="center", va="center")
            tx += w

    # ---------------------------------------------------------------- checks and free space
    def clash(self):
        """True if two texts overlap, a text leaves the sheet or leaves no ink: the answer key must be readable."""
        self.fig.canvas.draw()
        rd = self.fig.canvas.get_renderer()
        px = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].astype(int)
        ink = np.abs(px - px[3, 3]).sum(2) > 90
        bb = []
        for t in self.ax.texts:
            if not t.get_text():
                continue
            b = t.get_window_extent(rd)
            if b.x0 < 2 or b.y0 < 2 or b.x1 > S.PX[0] - 2 or b.y1 > S.PX[1] - 2:
                return True
            if ink[S.PX[1] - int(b.y1):S.PX[1] - int(b.y0), int(b.x0):int(b.x1) + 1].sum() < 4 * len(t.get_text().strip()):
                return True
            bb.append((b.x0 + 1, b.y0 + 1.5, b.x1 - 1, b.y1 - 1.5))
        a = np.array(bb)
        hit = ((a[:, None, 0] < a[None, :, 2]) & (a[None, :, 0] < a[:, None, 2])
               & (a[:, None, 1] < a[None, :, 3]) & (a[None, :, 1] < a[:, None, 3]))
        return bool(hit.sum() > len(a))

    def free_square(self, sizes=(85, 70, 55, 45)):
        """An empty square (sheet mm) for the isometric view, or None."""
        self.fig.canvas.draw()
        g = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].astype(int)
        ink = (np.abs(g - g[3, 3]).sum(2) > 30).astype(int)
        acc = np.pad(ink.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        k = g.shape[1] / A3[0]
        for s in sizes:
            spots = []
            for x in range(18, int(A3[0] - 18 - s), 6):
                for y in range(12, int(A3[1] - 12 - s), 6):
                    c0, c1 = int(x * k), int((x + s) * k)
                    r0, r1 = int((A3[1] - y - s) * k), int((A3[1] - y) * k)
                    if acc[r1, c1] - acc[r0, c1] - acc[r1, c0] + acc[r0, c0] == 0:
                        spots.append((x, y, s))
            if spots:
                return self.c.r.choice(spots)
        return None

    def isometric(self, solid, box):
        spot = self.free_square()
        if not spot:
            return
        x, y, size = spot
        v = View(np.array((1, -1, 1)) / math.sqrt(3), np.array((1, 1, 0)) / math.sqrt(2))
        p = Placed(v, box, 0, 0, 1)
        s = 0.86 * size / max(p.w, p.h)
        self.view(Placed(v, box, x + (size - p.w * s) / 2, y + (size - p.h * s) / 2, s), solid, False)


# ------------------------------------------------------------------------------------------------- layouts

def _stack(want, sizes, lo, hi, gap=2.2):
    """Label centres close to `want`, in order, without overlap, inside [lo, hi]. None if they do not fit."""
    if sum(sizes) + gap * (len(sizes) - 1) > hi - lo:
        return None
    order = sorted(range(len(want)), key=lambda i: want[i])
    pos, y = {}, lo
    for i in order:
        pos[i] = max(want[i], y + sizes[i] / 2)
        y = pos[i] + sizes[i] / 2 + gap
    top = hi
    for i in reversed(order):
        pos[i] = min(pos[i], top - sizes[i] / 2)
        top = pos[i] - sizes[i] / 2 - gap
    return [pos[i] for i in range(len(want))]


# Up to 24 December 2026 the plan view of first-angle sheets was drawn as a mirror image: the front edge of the part lay next to the front view,
# where the standard puts it at the bottom, away from the front view. The published sheets were made that way, so it stays the default here.
MIRRORED_FIRST = True


def draw_block(part, solid, projection, c):
    """Milled block. Returns (sheet, scale, hole records as printed), or None if the callouts do not fit."""
    p, sh, r = part.p, Sheet3(c), c.r
    L, W, H = p["L"], p["W"], p["H"]
    first = projection == "first"
    ng = len(part.holes) + (1 if p["pocket"] else 0)
    chain = not c.ordinate
    left = 62 if c.sides == "both" else 26
    gap = (16 + 7 * ng) if chain else 30
    rcol = (10 + 9 * ng) if chain else 18
    s = min((AREA[2] - AREA[0] - left - gap - rcol - 40) / (L + W), (AREA[3] - AREA[1] - gap - 34) / (W + H)) * r.uniform(0.8, 1)
    front_v, top_v = View((0, -1, 0), (1, 0, 0)), View((0, 0, 1), (1, 0, 0), flip=first and MIRRORED_FIRST)
    side_v = View((-1, 0, 0), (0, -1, 0)) if first else View((1, 0, 0), (0, 1, 0))
    box = [(x, y, z) for x in (0, L) for y in (0, W) for z in (0, H)]
    ox = AREA[0] + left - 14
    if first and not MIRRORED_FIRST:  # the position sizes are under the plan view, the length is between the views
        top = Placed(top_v, box, ox, AREA[1] + gap - 6, s)
        front = Placed(front_v, box, ox, top.oy + W * s + 22, s)
    elif first:
        top = Placed(top_v, box, ox, AREA[1] + 16, s)
        front = Placed(front_v, box, ox, top.oy + W * s + gap, s)
    else:
        front = Placed(front_v, box, ox, AREA[1] + 14, s)
        top = Placed(top_v, box, ox, front.oy + H * s + gap, s)
    side = Placed(side_v, box, ox + L * s + rcol + 12, front.oy, s)
    for pl in (front, top, side):
        sh.view(pl, solid)

    flipped = first and MIRRORED_FIRST
    out = 1 if not flipped else -1
    near, far = (top.oy, top.oy + top.h) if not flipped else (top.oy + top.h, top.oy)
    xr = top.ox + top.w
    tol = lambda: r.choice((" ±0.05", " ±0.1", " ±0.2")) if r.random() < 0.25 else ""
    sh.hdim(top.ox, xr, far, far + out * 12, fmt(L) + tol())
    sh.vdim(top.oy, top.oy + top.h, top.ox, top.ox - 9, fmt(W) + tol())
    sh.vdim(front.oy, front.oy + front.h, front.ox, front.ox - 9, fmt(H) + tol())

    feats = [(sorted({a for a, _ in g.centres}), sorted({b for _, b in g.centres})) for g in part.holes]
    if p["pocket"]:
        x0, y0, pl, pw, pd = p["pocket"]
        feats.append(([x0, x0 + pl], [y0, y0 + pw]))
        fr = front((L, 0, H))
        sh.vdim(front((L, 0, H - pd))[1], fr[1], fr[0], fr[0] + 7, fmt(pd))
    X = lambda v: top((v, 0, H))[0]
    Y = lambda v: top((0, v, H))[1]
    if chain:
        for row, (xs, ys) in enumerate(feats):
            yr, xd = near - out * (6 + 7 * row), xr + 8 + 9 * row
            sh.hdim(top.ox, X(xs[0]), near, yr, fmt(xs[0]))
            sh.vdim(Y(0), Y(ys[0]), xr, xd, fmt(ys[0]))
            if len(xs) > 1:
                sh.hdim(X(xs[0]), X(xs[1]), near, yr, fmt(xs[1] - xs[0]))
            if len(ys) > 1:
                sh.vdim(Y(ys[0]), Y(ys[1]), xr, xd, fmt(ys[1] - ys[0]))
    else:
        sh.ordinate([(X(v), v) for v in {0, *(x for xs, _ in feats for x in xs)}], True, near, near - out * 9)
        sh.ordinate([(Y(v), v) for v in {0, *(y for _, ys in feats for y in ys)}], False, xr, xr + 8)

    # hole callouts: one per group, or one per hole, in columns left and right of the plan view
    records, labels = [], []
    single = c.per_hole and sum(len(g.centres) for g in part.holes) <= 9
    for g in part.holes:
        text, change = c.hole(g, 1 if single else None)
        records.append(dict(g.record(), **change))
        rad = (g.cbore[0] if g.cbore else g.csink or g.dia) / 2 * s
        for a, b in g.centres:
            cx, cy = top((a, b, H))
            sh.centre_mark(cx, cy, rad)
            if g.kind == "tapped":
                sh.arc(cx, cy, int(g.thread[1:].split("x")[0]) / 2 * s)
        for a, b in (g.centres if single else [r.choice(g.centres)]):
            cx, cy = top((a, b, H))
            labels.append((cx, cy, rad, "\n".join(text)))
    mid = top.ox + top.w / 2
    for lhs in (True, False):
        grp = [q for q in labels if (c.sides == "both" and q[0] < mid) == lhs]
        if not grp:
            continue
        size = [(t.count("\n") + 1) * c.fs * 0.43 for *_, t in grp]
        lo, hi = (72, top.oy + top.h + 12) if first else (top.oy + (2 if chain else -2), AREA[3] + 4)
        ys = _stack([q[1] + r.uniform(-4, 8) for q in grp], size, lo, hi)
        if ys is None:
            return None
        tx = top.ox - 17 if lhs else xr + (12 + 9 * len(feats) if chain else 24)
        for (cx, cy, rad, t), ty in zip(grp, ys):
            d = math.hypot(tx - cx, ty - cy) or 1
            sh.leader(cx + rad * (tx - cx) / d, cy + rad * (ty - cy) / d, tx, ty, t, raw=True)
    if p["chamfer"]:
        cx, cy = top((L, W, H))
        k, q = p["chamfer"], 0.5 if not c.round else 1 - math.sqrt(0.5)
        ex, ey = cx - k * q * s, cy - out * k * q * s
        if c.round:  # a radius is a dimension, not a callout: kept out of both keys, and never drawn for read_dims
            sh._arrow((ex, ey), (ex + 7, ey + out * 7), "-|>")
            sh._text(ex + 7.6, ey + out * 8, f"R{c.num(k)}", ha="left", va="center")
        else:
            sh.leader(ex, ey, ex + 7, ey + out * 8, f"{c.count.format(n=4)}C{c.num(k)}", raw=True)
    if c.marks:
        sh.finish_mark(side.ox + side.w * 0.3, side.oy + side.h, r.choice(("1.6", "3.2", "0.8")))
        sh.frame(side.ox + side.w * 0.6, side.oy, side.ox + side.w * 0.6 + 5, side.oy - 9,
                 (r.choice(("∥", "⊥", "⏥")), r.choice(("0.1", "0.05", "0.02")), "A"))
    return sh, s, records, box


def draw_shaft(part, solid, projection, c):
    made = []

    def new(_):
        made.append(Sheet3(c))
        made[0].drop = fmt(sum(part.p["lens"])) if c.drop_overall else None
        return made[0]
    keep, S.Sheet = S.Sheet, new  # draw_shaft builds its own Sheet
    try:
        sh, s = S.draw_shaft(part, solid, "", projection, "std", c.r, False)
    finally:
        S.Sheet = keep
    R, Lt = max(part.p["dias"]) / 2, sum(part.p["lens"])
    return sh, s, hole_table(part), [(x, y, z) for x in (0, Lt) for y in (-R, R) for z in (-R, R)]


# --------------------------------------------------------------------------------------------- title block

NAMES = {"block": ["Mounting Plate", "Adapter Block", "Clamp Base", "Guide Block", "Sensor Bracket", "Spacer Block",
                   "Left Motor Plate", "Bearing Block", "Z Carriage", "Tool Holder", "Rail Support", "Gearbox Cover",
                   "Vise Jaw", "Camera Mount", "Manifold", "Probe Fixture", "Idler Plate", "Base Plate"],
         "shaft": ["Drive Shaft", "Idler Pin", "Spindle", "Guide Pin", "Adapter Shaft", "Stub Axle", "Tightening Rod",
                   "Lead Screw Nut", "Pivot Pin", "Roller", "Motor Shaft", "Standoff"]}
MATERIAL = ["EN AW-6082 T6", "EN AW-7075 T6", "6061-T6 Aluminum", "6061 T651", "AL6061-T6", "AISI 304", "SS316L", "1.4305",
            "1.4404", "C45E", "42CrMo4+QT", "AISI 1018", "S235JR", "Delrin", "POM-C", "PEEK", "Brass CZ121", "MIC6 Aluminum"]
FINISHES = ["Anodize clear", "Black anodize, 15 µm", "Hard anodize 25 µm", "Zinc plated Fe/Zn 8", "Black oxide",
            "Electropolished", "Passivated", "Bead blast", "As machined", "Powder coat black", "None"]
GENTOL = ["ISO 2768-m", "ISO 2768-mK", "ISO 2768-fH", "DIN ISO 2768-m", "±0.1", "±0.1 mm", "±0.2", "±0.05 mm", "±0.25"]
NOTES = ["DO NOT SCALE DRAWING", "BREAK ALL SHARP EDGES", "REMOVE ALL BURRS", "DEBURR ALL EDGES 0.2 MAX",
         "CLEAN AND DEGREASE PARTS", "PACK PARTS INDIVIDUALLY", "PART MARKING IN THIS REGION", "INSPECT 100%"]


def title_fields(part, solid, scale, c):
    r = c.r
    opt = lambda p, v: None if r.random() < p else v
    kg = solid.val().Volume() * r.choice((2.7, 2.7, 7.85, 7.9, 1.41)) / 1e6
    case = r.choice((str, str.upper))
    no = r.choice((f"{r.choice(('DB', 'RFQ', 'MC', 'PRT'))}-{r.randint(1000, 9999)}-{r.randint(1, 99):02d}",
                   f"{r.randint(1, 99):03d}-{''.join(r.choices('ABCDEFGHKLMPRST', k=3))}-{r.randint(1, 9):02d}",
                   f"{r.choice('ABCDM')}{r.randint(10000, 99999)}", f"{r.randint(100000, 999999)}"))
    return {"title": case(r.choice(NAMES[part.family])), "drawing_no": opt(0.35, no),
            "revision": opt(0.4, r.choice(("A", "B", "C", "D", "1", "2", "3", "01", "02", "1.0", "R2"))),
            "material": opt(0.25, r.choice(MATERIAL)), "finish": opt(0.45, r.choice(FINISHES)),
            "general_tolerance": opt(0.45, r.choice(GENTOL)), "scale": opt(0.12, scale),
            "mass": opt(0.6, r.choice((f"{kg:.2f} kg", f"{kg * 1000:.1f} g")) if kg >= 0.1 else f"{kg * 1000:.1f} g"),
            "roughness": opt(0.65, r.choice(("Ra 3.2", "Ra 1.6", "Ra 6.3", "Ra 0.8")))}


LABEL = {"title": ("TITLE:", "Title", "TITLE"), "drawing_no": ("DWG. NO.", "Drawing no.", "PART NO."),
         "revision": ("REV", "Rev.", "REVISION"), "material": ("MATERIAL", "Material", "MATL"),
         "finish": ("FINISH", "Finish", "SURFACE FINISH"), "general_tolerance": ("GENERAL TOLERANCE", "General tol.", "TOLERANCES"),
         "scale": ("SCALE", "Scale", "SCALE:"), "mass": ("WEIGHT", "Mass", "MASS")}


def title_block(sh, f, projection, c):
    r, ax = c.r, sh.ax
    k = r.randrange(3)
    x1, y0 = A3[0] - (14 if c.border == "zones" else 8), 8
    date = r.choice(("{m}/{d}/{y}", "{y}-{m:02d}-{d:02d}", "{d:02d}.{m:02d}.{y}")).format(
        y=r.randint(2016, 2026), m=r.randint(1, 12), d=r.randint(1, 28))
    who = f"{r.choice('ABCDEHJKLMPRST')}. {r.choice(('Vasquez', 'Meyer', 'Chen', 'Patel', 'Novak', 'Rossi', 'Kim', 'Silva'))}"
    lab = {n: v[k] for n, v in LABEL.items()}
    show = {n for n in LABEL if f[n] is not None or r.random() < 0.5}  # an absent field: an empty cell, or no cell
    if c.layout == "minimal":  # title, author, date, scale; anything else is a line of text on the sheet
        w = r.choice((95, 110, 125))
        rows = [[("", f["title"], 1.0)], [("Created by:", who, 0.55), ("last edited:", date, 0.45)],
                [(lab["scale"] if "scale" in show else "", f["scale"], 0.45), ("", "SHEET 1 OF 1", 0.55)]]
        if f["drawing_no"] or f["revision"]:
            rows.insert(1, [(lab["drawing_no"], f["drawing_no"], 0.72), (lab["revision"], f["revision"], 0.28)])
        hs = [8] * len(rows)
        loose = ("material", "finish", "general_tolerance", "mass")
    elif c.layout == "grid":
        w = r.choice((150, 165))
        rows = [[(lab["title"], f["title"], 0.7), ("SIZE", r.choice(("A3", "A", "B", "A4")), 0.3)],
                [(lab["drawing_no"], f["drawing_no"], 0.6), (lab["revision"], f["revision"], 0.2), ("SHEET", "1 OF 1", 0.2)],
                [(lab["material"], f["material"], 0.5), (lab["finish"], f["finish"], 0.5)],
                [("DRAWN", who, 0.34), ("CHECKED", r.choice(("", who)), 0.33), ("DATE", date, 0.33)],
                [(lab["general_tolerance"], f["general_tolerance"], 0.4), (lab["scale"], f["scale"], 0.3), (lab["mass"], f["mass"], 0.3)]]
        hs, loose = [12, 10, 10, 9, 10], ()
        rows = [[q for q in row] for row in rows]
    else:  # strip
        w = r.choice((200, 225))
        rows = [[(lab[n], f[n], q) for n, q in (("material", .3), ("finish", .34), ("general_tolerance", .36))],
                [("DRAWN", who, 0.2), ("DATE", date, 0.17), (lab["title"], f["title"], 0.36), (lab["drawing_no"], f["drawing_no"], 0.27)],
                [(lab["scale"], f["scale"], 0.2), (lab["mass"], f["mass"], 0.25), (lab["revision"], f["revision"], 0.15),
                 ("SHEET", "1/1", 0.15), ("SIZE", "A3", 0.25)]]
        hs, loose = [11, 12, 11], ()
        if r.random() < 0.5:
            rows.reverse()
    hidden = {lab[n] for n in LABEL if n not in show}
    x0, y = x1 - w, y0 + sum(hs)
    top = y
    for row, h in zip(rows, hs):
        x = x0
        for label, val, q in row:
            ax.add_patch(plt.Rectangle((x, y - h), w * q, h, fill=False, lw=0.5, ec=c.grey))
            if label and label not in hidden:
                ax.text(x + 1, y - 0.8, label, fontsize=4.4, va="top", family=sh.font, color="#444")
            if val:
                size = 8.5 if val == f["title"] else 6.6
                ax.text(x + w * q / 2 if not label else x + 2, y - h + 1.1, val, fontsize=size, va="bottom",
                        ha="center" if not label else "left", family=sh.font)
            x += w * q
        y -= h
    if c.projection == "symbol":
        sh.projection_symbol(x0 + 6, top + 6, projection == "first")
    elif c.projection == "text":
        ax.text(x0 + 2, top + 2, f"{projection.upper()} ANGLE PROJECTION", fontsize=5.6, family=sh.font, va="bottom")
    lines = [r.choice(("ALL DIMENSIONS IN mm", "Dimensions are in mm.", "UNITS: MM"))]
    if loose:
        pre = {"material": "Material: ", "finish": "Finish: ", "general_tolerance": "General tolerance: ", "mass": "Total mass: "}
        lines += [pre[n] + f[n] for n in loose if f[n]]
    if f["roughness"]:
        lines.append(f"SURFACE ROUGHNESS {f['roughness']} UNLESS STATED")
    lines += r.sample(NOTES, r.randint(1, 3))
    num = r.random() < 0.5
    nx, ny = 17, 60
    ax.text(nx, ny, "\n".join(([r.choice(("NOTES:", "NOTE"))] if num else []) + [f"{i}. {t}" if num else t for i, t in enumerate(lines, 1)]),
            fontsize=r.uniform(5.4, 6.6), va="top", ha="left", family=sh.font, linespacing=1.35)


# --------------------------------------------------------------------------------------------------- render

def scan(img, r):
    """Clean export (55%), light scan, heavy scan, low resolution, or a black-and-white fax-like copy."""
    mode = r.choices(("clean", "light", "heavy", "low", "bw"), (55, 18, 10, 10, 7))[0]
    if mode == "clean":
        return img
    bg = img.getpixel((2, 2))
    if mode in ("light", "heavy"):
        a, b = (0.6, 0.5) if mode == "light" else (1.5, 0.8)
        img = img.rotate(r.uniform(-a, a), resample=Image.BICUBIC, fillcolor=bg).filter(ImageFilter.GaussianBlur(r.uniform(0.2, b)))
        x = np.asarray(img).astype(float)
        g = np.random.default_rng(r.randrange(2**32))
        x = x * (1 - r.uniform(0, 0.12) * np.linspace(0, 1, x.shape[1])[None, :, None]) + g.normal(0, r.uniform(1, 3 if mode == "light" else 8), x.shape[:2])[..., None]
        img = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    elif mode == "low":
        k = r.uniform(0.68, 0.85)
        img = img.resize((int(img.width * k), int(img.height * k)), Image.BILINEAR).resize(img.size, Image.BILINEAR)
    else:
        t = r.randint(165, 205)
        img = img.convert("L").point(lambda v: 255 if v > t else 0).convert("RGB")
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=r.randint(50, 85))
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def solid_of(part, c):
    if part.family == "block" and part.p["chamfer"] and c.round:
        p = part.p
        s = cq.Workplane("XY").box(p["L"], p["W"], p["H"], centered=False).edges("|Z").fillet(p["chamfer"])
        if p["pocket"]:
            x0, y0, pl, pw, pd = p["pocket"]
            s = s.cut(cq.Workplane("XY").box(pl, pw, pd + 1, centered=False).translate((x0, y0, p["H"] - pd)))
        return _cut_holes(s, part.holes, p["H"])
    return build(part)


def make(split, i, conv=None):
    """One item. The task is drawn first; the part and its conventions are resampled until the sheet is readable."""
    r = random.Random(SEED[split] + i)
    kind = r.choices(list(WEIGHTS), list(WEIGHTS.values()))[0]
    for attempt in range(80):
        c = Conv(r, kind)
        for k, v in (conv or {}).items():
            setattr(c, k, v)
        fam = "shaft" if kind == "extract_profile" else r.choice(("block", "block", "block", "shaft"))
        part = sample(fam, r)
        if kind == "extract_holes" and not hole_table(part):
            continue
        solid, projection = solid_of(part, c), r.choice(("first", "third"))
        res = (draw_block if fam == "block" else draw_shaft)(part, solid, projection, c)
        if res is None:
            plt.close("all")
            continue
        sh, s, holes, box = res
        f = title_fields(part, solid, S._scale_label(s), c)
        title_block(sh, f, projection, c)
        if sh.clash() or (kind == "read_callouts" and not sh.callouts):
            plt.close("all")
            continue
        if c.iso:
            sh.isometric(solid, box)
        break
    else:
        raise RuntimeError(f"{split} {i}: no readable sheet in 80 tries")
    img = scan(sh.image(), r)
    note = ""
    if kind == "read_title":
        ans, scorer = dict(f, projection=None if c.projection == "none" else projection), "fields"
    elif kind == "read_dims":
        ans, scorer = list(sh.dims), "multiset"
    elif kind == "read_callouts":
        ans, scorer = list(sh.callouts), "multiset"
    elif kind == "extract_holes":
        ans, scorer = holes, "records"
        if any(h["depth"] is None for h in holes) or r.random() < 0.5:
            note = DEPTH_NOTE
    elif kind == "extract_envelope":
        ans, scorer = envelope(part), "envelope"
    else:
        ans, scorer = profile(part), "fields"
    return {"split": split, "id": i, "family": fam, "kind": kind, "stage": STAGE[kind], "scorer": scorer,
            "projection": projection, "style": f"v3-{c.layout}", "question": f"{DRAW} {Q[kind]}{note}{TAIL}",
            "image": img, "answer": json.dumps(ans, ensure_ascii=False)}
