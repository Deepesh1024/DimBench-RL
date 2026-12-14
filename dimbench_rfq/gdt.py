"""Feature control frames (GD&T) on DimBench-RFQ drawings, with an exact answer key.

A frame is sampled from rules that follow ASME Y14.5 practice (form tolerances take no datum, orientation needs one,
runout and coaxiality refer to an axis, Ø zones only where the toleranced feature is an axis or a hole), drawn with
every symbol built from lines and arcs (no GD&T font needed), and placed in empty space on a finished sheet with a
leader to a real edge or hole of the part. Only frames that were actually drawn go into the answer. Two sheet
layouts: 2D orthographic drawings from sheet.py, and shaded isometric 3D views with blue frames lying in the planes of
the part, the way model-based (PMI) drawings such as NIST's test cases present them.

Answer records use the read_gdt schema of real/nist/labels.json: {"type", "zone", "tol", "modifiers", "datums"}, one
record per frame line. Datum feature symbols, "4X" counts and projected zone heights are drawn but not answered, as
the question says.
"""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch, Polygon
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

TYPES = ["position", "profile_surface", "profile_line", "flatness", "straightness", "roundness", "cylindricity",
         "perpendicularity", "parallelism", "angularity", "circular_runout", "total_runout", "coaxiality", "symmetry"]
# Position and surface profile are the most used controls in practice; every other symbol stays common enough to learn.
WEIGHTS = [5, 3.5, 1, 1.2, 1, 1, 1, 2, 1.2, 1, 1, 1, 1, 1]
FORM = {"flatness", "straightness", "roundness", "cylindricity"}
ORIENT = {"perpendicularity", "parallelism", "angularity"}
LETTERS = "ABCDEFGHJK"
SMALL = [0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.08, 0.1, 0.15, 0.2]
LARGE = [0.01, 0.02, 0.025, 0.03, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.2, 1.5, 2, 2.5]
FONT = FontProperties(family="DejaVu Sans")
FONT_OBLIQUE = FontProperties(family="DejaVu Sans", style="oblique")
BLUE = ["#1010ff", "#2030e0", "#0000cc"]  # 3D annotation colours


# ------------------------------------------------------------------------------------------------------ sampling

def _datums(r, letters, k, dmods):
    """k datum references in order; secondary and tertiary may carry (M)/(L); sometimes a common datum A-B."""
    if k == 0:
        return []
    picks = [letters[0]] + r.sample(letters[1:], k - 1) if r.random() < 0.8 else r.sample(letters, k)
    out = []
    for n, d in enumerate(picks):
        if n and dmods and r.random() < 0.25:
            d += "(M)" if r.random() < 0.8 else "(L)"
        out.append(d)
    return out


def sample_frame(r, letters):
    """One frame: a list of rows (two for a composite frame) and the printed extras."""
    t = r.choices(TYPES, WEIGHTS)[0]
    zone, mods, k, dmods, composite = None, [], 0, False, False
    pool = SMALL
    if t in FORM:
        if t == "straightness" and r.random() < 0.3:
            zone = "dia"
            if r.random() < 0.4:
                mods.append("M")
        if r.random() < 0.08:
            mods.append("F")
    elif t in ("profile_surface", "profile_line"):
        pool = LARGE
        k = r.choices([0, 1, 2, 3], [2, 2, 1, 3])[0]
        if r.random() < 0.08:
            mods.append("U")
        composite = t == "profile_surface" and k >= 1 and r.random() < 0.15
    elif t in ORIENT:
        pool = LARGE[:12]
        k = r.choices([1, 2], [3, 1])[0]
        if t != "angularity" and r.random() < 0.3:
            zone = "dia"
            if r.random() < 0.4:
                mods.append("M")
        elif r.random() < 0.1:
            mods.append("T")
        if zone and r.random() < 0.1:
            mods.append("P")
    elif t == "position":
        pool = LARGE
        k = r.choices([1, 2, 3], [1, 1, 4])[0]
        zone = "dia" if r.random() < 0.85 else (None if r.random() < 0.8 else "sph")
        u = r.random()
        if u < 0.45:
            mods.append("M")
        elif u < 0.53:
            mods.append("L")
        if zone == "dia" and r.random() < 0.1:
            mods.append("P")
        dmods = True
        composite = k >= 2 and r.random() < 0.15
    elif t in ("circular_runout", "total_runout", "coaxiality", "symmetry"):
        k = 1
        zone = "dia" if t == "coaxiality" else None
    tol = r.choice(pool)
    if t == "position" and "M" in mods and r.random() < 0.05:
        tol = 0
    common = t in ("circular_runout", "total_runout", "coaxiality") and len(letters) >= 2 and r.random() < 0.3
    datums = [f"{letters[0]}-{letters[1]}"] if common else _datums(r, letters, k, dmods)
    rows = [dict(type=t, zone=zone, tol=tol, modifiers=mods, datums=datums)]
    if composite:  # lower row: a finer tolerance to fewer of the same datums (pattern-locating vs feature-relating)
        finer = [v for v in pool if v < tol] or [tol]
        rows.append(dict(type=t, zone=zone, tol=r.choice(finer), modifiers=list(mods), datums=datums[:r.randint(0, len(datums) - 1)]))
    count = r.choice([0, 0, 0, 2, 3, 4, 4, 6, 8]) if t in ("position", "perpendicularity", "parallelism") else 0
    return dict(rows=rows, count=count, projected=r.choice([8, 10, 12, 15, 20]) if "P" in mods else None)


# ------------------------------------------------------------------------------------------------------ printing

def tol_text(v, style):
    """How a tolerance value is printed: '0.05', '.05' (inch-style leading dot) or '0.050' (padded)."""
    if v == 0:
        return "0"
    s = f"{v:g}"
    if style == "dot" and s.startswith("0."):
        return s[1:]
    if style == "pad" and "." in s and len(s.split(".")[1]) < 3:
        return f"{v:.3f}"
    return s


def _em_w(s):
    """Approximate DejaVu Sans advance width of s, in em."""
    w = 0
    for ch in s:
        w += 0.32 if ch in ".,:" else 0.36 if ch in "-()" else 0.64 if ch.isdigit() else 0.8 if ch in "ØS⌀" else 0.72
    return w


# --------------------------------------------------------------------------------------------------- drawing


class Pen:
    """Draws in a frame's own coordinates (mm): local x along ex, local y along ey, origin (x0, y0) on the sheet.
    ex = (1, 0), ey = (0, 1) is an upright frame; a sheared pair puts the frame in the plane of a face on a 3D view.
    Text is drawn as glyph outlines so it shears with the frame."""

    def __init__(self, ax, x0, y0, ex=(1.0, 0.0), ey=(0.0, 1.0), lw=0.45, color="k", font=FONT):
        self.ax, self.lw, self.color, self.font = ax, lw, color, font
        self.o, self.ex, self.ey = np.array([x0, y0], float), np.array(ex, float), np.array(ey, float)

    def pt(self, x, y):
        p = self.o + x * self.ex + y * self.ey
        return float(p[0]), float(p[1])

    def line(self, pts, closed=False, fill=False, lw=None):
        q = [self.pt(x, y) for x, y in pts]
        if fill:
            self.ax.add_patch(Polygon(q, closed=True, fc=self.color, ec=self.color, lw=lw or self.lw))
            return
        if closed:
            q.append(q[0])
        self.ax.plot([a for a, _ in q], [b for _, b in q], color=self.color, lw=lw or self.lw, solid_capstyle="round")

    def circle(self, x, y, rad, lw=None):
        t = np.linspace(0, 2 * np.pi, 48)
        self.line(list(zip(x + rad * np.cos(t), y + rad * np.sin(t))), lw=lw)

    def arc(self, x, y, rad, a0, a1):
        t = np.radians(np.linspace(a0, a1, 30))
        self.line(list(zip(x + rad * np.cos(t), y + rad * np.sin(t))))

    def text(self, x, y, s, em, ha="center"):
        """s with its cap height centred on local y, em mm high, centred on x (or starting at x for ha="left")."""
        tp = TextPath((0, 0), s, size=em, prop=self.font)
        b = tp.get_extents()
        dx = -(b.x0 + b.x1) / 2 if ha == "center" else -b.x0
        m = Affine2D().translate(x + dx, y - 0.365 * em) + Affine2D(np.array(
            [[self.ex[0], self.ey[0], self.o[0]], [self.ex[1], self.ey[1], self.o[1]], [0, 0, 1]]))
        self.ax.add_patch(PathPatch(m.transform_path(tp), fc=self.color, ec="none", lw=0))


def symbol(p, t, x, y, h):
    """GD&T symbol t in the h x h cell with lower-left corner (x, y)."""
    def P(u, v):
        return x + u * h, y + v * h
    c = P(0.5, 0.5)
    if t == "position":
        p.circle(*c, 0.24 * h)
        p.line([P(0.18, 0.5), P(0.82, 0.5)])
        p.line([P(0.5, 0.18), P(0.5, 0.82)])
    elif t == "flatness":
        p.line([P(0.16, 0.34), P(0.62, 0.34), P(0.84, 0.66), P(0.38, 0.66)], closed=True)
    elif t == "straightness":
        p.line([P(0.18, 0.5), P(0.82, 0.5)])
    elif t == "roundness":
        p.circle(*c, 0.27 * h)
    elif t == "cylindricity":
        rr = 0.21 * h
        p.circle(*c, rr)
        d = (math.cos(math.radians(62)), math.sin(math.radians(62)))
        for sg in (1, -1):
            ox, oy = c[0] - sg * rr * d[1], c[1] + sg * rr * d[0]
            p.line([(ox - 0.36 * h * d[0], oy - 0.36 * h * d[1]), (ox + 0.36 * h * d[0], oy + 0.36 * h * d[1])])
    elif t in ("profile_line", "profile_surface"):
        p.arc(*P(0.5, 0.32), 0.3 * h, 0, 180)
        if t == "profile_surface":
            p.line([P(0.2, 0.32), P(0.8, 0.32)])
    elif t == "perpendicularity":
        p.line([P(0.18, 0.24), P(0.82, 0.24)])
        p.line([P(0.5, 0.24), P(0.5, 0.8)])
    elif t == "parallelism":
        p.line([P(0.24, 0.22), P(0.5, 0.78)])
        p.line([P(0.5, 0.22), P(0.76, 0.78)])
    elif t == "angularity":
        p.line([P(0.18, 0.24), P(0.82, 0.24)])
        p.line([P(0.18, 0.24), P(0.68, 0.76)])
    elif t in ("circular_runout", "total_runout"):
        ends = [(0.3, 0.2, 0.62, 0.74)] if t == "circular_runout" else [(0.2, 0.2, 0.48, 0.74), (0.46, 0.2, 0.74, 0.74)]
        for u0, v0, u1, v1 in ends:
            p.line([P(u0, v0), P(u1, v1)])
            a = math.atan2((v1 - v0), (u1 - u0))
            tip = P(u1, v1)
            back = [(tip[0] - 0.2 * h * math.cos(a + s), tip[1] - 0.2 * h * math.sin(a + s)) for s in (0.35, -0.35)]
            p.line([tip, back[0], back[1]], fill=True)
        if t == "total_runout":
            p.line([P(0.2, 0.2), P(0.46, 0.2)])
    elif t == "coaxiality":
        p.circle(*c, 0.29 * h)
        p.circle(*c, 0.14 * h)
    elif t == "symmetry":
        p.line([P(0.14, 0.5), P(0.86, 0.5)])
        p.line([P(0.27, 0.27), P(0.73, 0.27)])
        p.line([P(0.27, 0.73), P(0.73, 0.73)])


def circled(p, x, y, letter, cap):
    """A circled modifier letter centred at (x, y)."""
    p.circle(x, y, cap * 0.85, lw=0.35)
    p.text(x, y, letter, cap * 1.05)


def _cell_parts(row, style, dia_glyph):
    """The tolerance cell's printed pieces: strings and circled letters, left to right."""
    z = {"dia": dia_glyph, "sph": "S" + dia_glyph}.get(row["zone"], "")
    parts = [("t", z + tol_text(row["tol"], style))]
    for m in row["modifiers"]:
        parts.append(("c", m))
    return parts


def _datum_parts(d):
    out, s = [], d
    while s:
        if s.startswith("(M)") or s.startswith("(L)"):
            out.append(("c", s[1]))
            s = s[3:]
        else:
            out.append(("t", s[0]))
            s = s[1:]
    return out


def _parts_w(parts, cap):
    em = cap / 0.73
    return sum(_em_w(s) * em if k == "t" else 2.0 * cap for k, s in parts) + 0.35 * cap * (len(parts) - 1)


def _draw_parts(p, parts, x, ymid, cap):
    em = cap / 0.73
    for k, s in parts:
        if k == "t":
            w = _em_w(s) * em
            p.text(x + w / 2, ymid, s, em)
        else:
            w = 2.0 * cap
            circled(p, x + w / 2, ymid, s, cap)
        x += w + 0.35 * cap


def frame_size(fr, h, style, dia_glyph, k=0.42):
    """Width and height (mm) of the frame's boxes, and each row's cells. k: text cap height over cell height."""
    cap = k * h
    rows = []
    for row in fr["rows"]:
        tc = _cell_parts(row, style, dia_glyph)
        if fr["projected"] and "P" in row["modifiers"]:
            tc = tc + [("t", str(fr["projected"]))]
        tw = max(_parts_w(tc, cap) + 1.2 * cap, 1.6 * h)
        dws = [max(_parts_w(_datum_parts(d), cap) + 1.0 * cap, h) for d in row["datums"]]
        rows.append((tc, tw, dws))
    w = h + max(tw + sum(dws) for _, tw, dws in rows)
    return w, h * len(rows), rows


def _above(fr):
    return " ".join(x for x in (f"{fr['count']}X" if fr["count"] else "", fr.get("above") or "") if x)


def extent(fr, h, style, dia_glyph, k=0.42):
    """Local box (x0, y0, x1, y1) of everything drawn with the frame: the boxes, the count or size above, a note or
    datum feature symbol below."""
    w, H, _ = frame_size(fr, h, style, dia_glyph, k)
    em = k * h / 0.73
    ab = _above(fr)
    y1 = H + 1.25 * h if ab else H
    x1 = max(w, _em_w(ab) * em) if ab else w
    y0 = 0.0
    if fr.get("datum_below"):
        y0 = -2.0 * h
    if fr.get("below"):
        y0 -= 1.3 * h
        x1 = max(x1, _em_w(fr["below"]) * em)
    return 0.0, y0, x1, y1


def draw_frame(ax, fr, x0, y0, ex, ey, h, style, dia_glyph, color="k", k=0.42, font=FONT):
    """Draw the frame with the lower-left corner of its boxes at (x0, y0), in the plane (ex, ey)."""
    p = Pen(ax, x0, y0, ex, ey, color=color, font=font)
    cap = k * h
    em = cap / 0.73
    w, H, rows = frame_size(fr, h, style, dia_glyph, k)
    p.line([(0, 0), (h, 0), (h, H), (0, H)], closed=True)
    symbol(p, fr["rows"][0]["type"], 0, (H - h) / 2, h)
    for i, (tc, tw, dws) in enumerate(rows):
        yb = H - (i + 1) * h  # first row on top
        x = h
        rw = tw + sum(dws)
        p.line([(h, yb), (h + rw, yb), (h + rw, yb + h), (h, yb + h)], closed=True)
        _draw_parts(p, tc, x + 0.6 * cap, yb + h / 2, cap)
        x += tw
        for d, dw in zip(fr["rows"][i]["datums"], dws):
            p.line([(x, yb), (x, yb + h)])
            dp = _datum_parts(d)
            _draw_parts(p, dp, x + (dw - _parts_w(dp, cap)) / 2, yb + h / 2, cap)
            x += dw
    ab = _above(fr)
    if ab:
        p.text(0, H + 0.7 * h, ab, em, ha="left")
    y = 0.0
    if fr.get("datum_below"):  # the frame's feature is itself a datum: symbol hung under the frame
        xc = min(w - 0.6 * h, h + 1.2 * h)
        p.line([(xc - 0.4 * h, 0), (xc + 0.4 * h, 0), (xc, -0.55 * h)], closed=True)
        p.line([(xc, -0.55 * h), (xc, -1.0 * h)])
        p.line([(xc - 0.5 * h, -1.0 * h), (xc + 0.5 * h, -1.0 * h), (xc + 0.5 * h, -2.0 * h), (xc - 0.5 * h, -2.0 * h)],
               closed=True)
        p.text(xc, -1.5 * h, fr["datum_below"], em)
        y = -2.0 * h
    if fr.get("below"):
        p.text(0, y - 0.7 * h, fr["below"], em, ha="left")
    return w, H


def datum_symbol(ax, x, y, letter, side, h, color="k", k=0.42, font=FONT):
    """Datum feature symbol: a filled triangle on the edge point (x, y), a stem along `side`, and the boxed letter.
    Returns its sheet box."""
    dx, dy = side
    p = Pen(ax, x, y, (dy, -dx), (dx, dy), color=color)  # local y runs away from the edge
    p.line([(-0.45 * h, 0), (0.45 * h, 0), (0, 0.75 * h)], fill=True, lw=0.4)
    p.line([(0, 0.75 * h), (0, 2.0 * h)])
    q = Pen(ax, *p.pt(0, 2.5 * h), color=color, font=font)  # the box and letter stay upright
    q.line([(-0.5 * h, -0.5 * h), (0.5 * h, -0.5 * h), (0.5 * h, 0.5 * h), (-0.5 * h, 0.5 * h)], closed=True)
    q.text(0, 0, letter, k * h / 0.73)
    cx, cy = p.pt(0, 2.5 * h)
    return (min(x, cx) - 0.6 * h, min(y, cy) - 0.6 * h, max(x, cx) + 0.6 * h, max(y, cy) + 0.6 * h)


# ---------------------------------------------------------------------------------------------------- placement

class Space:
    """Which parts of the sheet already hold ink, on a 1 px = 0.3 mm grid read off the rendered figure."""

    def __init__(self, sh, block_views=True):
        from .sheet import A3
        fig = sh.fig
        fig.canvas.draw()
        a = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
        bg = np.array([round(c * 255) for c in plt.matplotlib.colors.to_rgb(fig.get_facecolor())])
        self.occ = np.abs(a - bg).sum(-1) > 40  # ink: what a leader should not cross
        self.H, self.W = self.occ.shape
        self.k = self.W / A3[0]  # px per sheet mm
        self.blocked = self.occ.copy()  # ink and the inside of every view: where nothing new may go
        for x0, y0, x1, y1 in (sh.boxes if block_views else ()):  # a 3D view's empty corners stay usable
            r0, r1, c0, c1 = self.px(x0, y0, x1, y1)
            self.blocked[r0:r1, c0:c1] = True
        self._sum()

    def _sum(self):
        self.S = np.pad(self.blocked.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def px(self, x0, y0, x1, y1):
        """Sheet-mm box -> pixel rows/cols (row 0 is the top of the sheet), clipped."""
        c0, c1 = int(math.floor(x0 * self.k)), int(math.ceil(x1 * self.k))
        r0, r1 = int(math.floor(self.H - y1 * self.k)), int(math.ceil(self.H - y0 * self.k))
        return max(r0, 0), min(r1, self.H), max(c0, 0), min(c1, self.W)

    def ink(self, box):
        r0, r1, c0, c1 = self.px(*box)
        if r1 <= r0 or c1 <= c0:
            return 0
        S = self.S
        return int(S[r1, c1] - S[r0, c1] - S[r1, c0] + S[r0, c0])

    def take(self, box):
        r0, r1, c0, c1 = self.px(*box)
        self.occ[r0:r1, c0:c1] = True
        self.blocked[r0:r1, c0:c1] = True
        self._sum()

    def line_ink(self, a, b, skip_end=2.5):
        """Inked samples along a -> b, leaving out the last skip_end mm (where the leader meets the part)."""
        L = math.dist(a, b)
        n = max(int(L / 0.6), 1)
        hits = 0
        for i in range(n):
            t = i / n
            if L * (1 - t) < skip_end:
                break
            x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            r, c = int(self.H - y * self.k), int(x * self.k)
            if 0 <= r < self.H and 0 <= c < self.W and self.occ[r, c]:
                hits += 1
        return hits


def _runs(ln, tol=0.25):
    """Split a projected edge (finely sampled) into straight runs: chords no point strays more than tol mm from."""
    P = np.asarray(ln, float)
    out, i = [], 0
    while i < len(P) - 1:
        j = i + 1
        while j + 1 < len(P):
            a, b = P[i], P[j + 1]
            d = b - a
            n = np.hypot(*d)
            q = P[i + 1:j + 1] - a
            if n < 1e-9 or np.abs(d[0] * q[:, 1] - d[1] * q[:, 0]).max() / n > tol:
                break
            j += 1
        out.append((tuple(P[i]), tuple(P[j])))
        i = j
    return out


def _targets(sh, kind):
    """Leader targets: ("edge", point, direction, length) on straight visible edges, ("hole", centre, radius) at
    2D centre marks, or ("rim", point) on small closed edges (holes on a 3D view)."""
    out = []
    if kind == "hole":
        for x, y, rad in sh.marks:
            if rad > 0.8:
                out.append(("hole", (x, y), rad))
        for ln in sh.edges:
            if len(ln) > 8 and math.dist(ln[0], ln[-1]) < 0.5:
                xs, ys = [a for a, _ in ln], [b for _, b in ln]
                if math.hypot(max(xs) - min(xs), max(ys) - min(ys)) < 40:
                    out.append(("rim", ln[len(ln) // 3]))
        return out
    for ln in sh.edges:
        for (x0, y0), (x1, y1) in _runs(ln):
            L = math.dist((x0, y0), (x1, y1))
            if L > 6:
                out.append(("edge", ((x0 + x1) / 2, (y0 + y1) / 2), ((x1 - x0) / L, (y1 - y0) / L), L))
    return out


def place(sp, ext, ends, basis, target, r):
    """Best free spot for something with local box `ext` drawn in the plane `basis`, near the target: scored by
    leader length and the ink the leader crosses. Returns (origin, leader start, leader tip, sheet box) or None."""
    from .sheet import A3, TB
    ex, ey = (np.array(v, float) for v in basis)
    x0, y0, x1, y1 = ext
    corners = [a * ex + b * ey for a in (x0, x1) for b in (y0, y1)]
    mid = ((x0 + x1) / 2) * ex + ((y0 + y1) / 2) * ey
    t = np.array(target[1], float)
    best, pad = None, 1.5
    for _ in range(400):
        d, a = r.uniform(8, 75), r.uniform(0, 2 * math.pi)
        o = t + d * np.array([math.cos(a), math.sin(a)]) - mid
        cs = [o + c for c in corners]
        bx = (min(c[0] for c in cs), min(c[1] for c in cs), max(c[0] for c in cs), max(c[1] for c in cs))
        if bx[0] < 12 or bx[1] < 12 or bx[2] > A3[0] - 12 or bx[3] > A3[1] - 12:
            continue
        if bx[2] > A3[0] - 8 - TB[0] - 3 and bx[1] < 8 + TB[1] + 8 and sp.title_block:
            continue
        if sp.ink((bx[0] - pad, bx[1] - pad, bx[2] + pad, bx[3] + pad)):
            continue
        end = min((o + e[0] * ex + e[1] * ey for e in ends), key=lambda e: np.linalg.norm(e - t))
        if target[0] == "hole":
            u = math.atan2(end[1] - t[1], end[0] - t[0])
            tip = t + target[2] * np.array([math.cos(u), math.sin(u)])
        else:
            tip = t
        L = float(np.linalg.norm(end - tip))
        if L < 5:
            continue
        cost = L + 4 * sp.line_ink(tuple(end), tuple(tip))
        if best is None or cost < best[0]:
            best = (cost, o, end, tip, bx)
    return None if best is None else best[1:]


def leader(ax, a, tip, color="k", dot=False):
    if dot:  # a leader to a surface on a 3D view ends in a dot
        ax.plot([a[0], tip[0]], [a[1], tip[1]], color=color, lw=0.4)
        ax.add_patch(plt.Circle(tuple(tip), 0.6, color=color, lw=0))
        return
    ax.annotate("", tuple(tip), tuple(a), arrowprops=dict(arrowstyle="-|>", lw=0.4, color=color, mutation_scale=5,
                                                          shrinkA=0, shrinkB=0))


SIZES = [3.5, 4, 5, 6, 6.6, 8, 9, 10, 12, 14, 16, 20, 22, 25, 30, 35]
NOTES = ["4 COPLANAR SURFACES", "2 SURFACES", "ALL AROUND", "INDICATED AREA", "AT BOTTOM OF COUNTERBORES", "BOUNDARY",
         "EACH ELEMENT", "2X INDIVIDUALLY", "4X INDIVIDUALLY", "UNEQUALLY DISPOSED", "CONTINUOUS FEATURE"]


def _size_text(r):
    d = r.choice(SIZES)
    return r.choice([f"Ø{d:g} ±{r.choice([0.05, 0.1, 0.2]):g}", f"Ø{d:g} {r.choice(['H7', 'H8', 'G6', 'h6'])}",
                     f"Ø{d:g} +{r.choice([0.05, 0.1]):g}/-{r.choice([0.05, 0.1, 0.2]):g}", f"{d:g} ±{r.choice([0.1, 0.2]):g}",
                     f"Ø{d:g} THRU"])


def _planes(sh, pmi, r):
    """A plane (ex, ey) for one annotation: upright, turned 90°, or (3D views) the plane of two model axes."""
    if not pmi:
        return ((1.0, 0.0), (0.0, 1.0)) if r.random() < 0.9 else ((0.0, 1.0), (-1.0, 0.0))
    if r.random() < 0.3:
        return (1.0, 0.0), (0.0, 1.0)
    axes = sh.iso_axes
    i, j = r.sample(range(3), 2)
    ex, ey = np.array(axes[i]), np.array(axes[j])
    ex, ey = ex / np.linalg.norm(ex), ey / np.linalg.norm(ey)
    if ex[0] < 0:
        ex = -ex
    if ex[0] * ey[1] - ex[1] * ey[0] < 0:  # keep it right-handed so text is not mirrored
        ey = -ey
    if abs(ex[0] * ey[1] - ex[1] * ey[0]) < 0.5:
        return (1.0, 0.0), (0.0, 1.0)
    return tuple(ex), tuple(ey)


def add_frames(sh, r, pmi=False):
    """Draw 1-12 frames, their datum feature symbols and (on 3D views) size callouts on a finished sheet. Returns
    the answer records, one per frame line drawn."""
    sp = Space(sh, block_views=not pmi)
    sp.title_block = not pmi
    h = r.uniform(5.5, 8.0) if pmi else r.uniform(5.2, 6.8)
    color = r.choice(BLUE) if pmi else "k"
    style = r.choices(["plain", "pad", "dot"], [5, 2, 1])[0]
    dia = "Ø" if r.random() < 0.8 else "⌀"
    k = r.uniform(0.42, 0.58) if pmi else r.uniform(0.4, 0.5)  # text size within the cells (NIST: about 0.55)
    font = FONT_OBLIQUE if pmi and r.random() < 0.5 else FONT
    letters = list("ABC") if r.random() < 0.7 else r.sample(LETTERS, r.randint(2, 5))
    letters += [x for x in LETTERS if x not in letters][:2]
    n = r.choices(range(1, 13), [1, 2, 3, 3, 3, 3, 3, 2, 2, 1, 1, 1])[0]  # NIST sheets: 2-14, median 8
    edges, holes = _targets(sh, "edge"), _targets(sh, "hole")
    records, used, hung = [], set(), set()
    for _ in range(n * 3):
        if len(records) >= n:
            break
        fr = sample_frame(r, letters)
        row = fr["rows"][0]
        on_hole = row["zone"] == "dia" and row["type"] in ("position", "perpendicularity", "parallelism", "coaxiality")
        if on_hole and r.random() < (0.6 if pmi else 0.3):
            fr["above"] = _size_text(r)
        if r.random() < (0.12 if pmi else 0.05):
            fr["below"] = r.choice(NOTES)
        free = [x for x in letters if x not in "".join(row["datums"]) and x not in hung]
        if free and r.random() < (0.2 if pmi else 0.08):
            fr["datum_below"] = free[0]
        pool = holes if on_hole and holes else edges
        if not pool:
            continue
        target = r.choice(pool)
        basis = _planes(sh, pmi, r)
        w, H, _ = frame_size(fr, h, style, dia, k)
        spot = place(sp, extent(fr, h, style, dia, k), [(0, H / 2), (w, H / 2)], basis, target, r)
        if spot is None:
            continue
        o, end, tip, bx = spot
        draw_frame(sh.ax, fr, o[0], o[1], basis[0], basis[1], h, style, dia, color, k, font)
        leader(sh.ax, end, tip, color, dot=pmi and target[0] == "edge" and r.random() < 0.5)
        sp.take(bx)
        records += fr["rows"]
        if fr.get("datum_below"):
            hung.add(fr["datum_below"])
        for rw in fr["rows"]:
            for d in rw["datums"]:
                used.update(c for c in d.replace("(M)", "").replace("(L)", "") if c.isalpha())
    if pmi:  # plain size callouts with leaders, as printed next to the frames on 3D views
        for _ in range(r.randint(0, 4)):
            s = _size_text(r)
            em = k * h / 0.73
            wt = _em_w(s) * em
            basis = _planes(sh, pmi, r)
            if not edges:
                break
            spot = place(sp, (0, -0.6 * h, wt, 0.6 * h), [(0, 0), (wt, 0)], basis, r.choice(edges), r)
            if spot:
                o, end, tip, bx = spot
                Pen(sh.ax, o[0], o[1], *basis, color=color, font=font).text(0, 0, s, em, ha="left")
                leader(sh.ax, end, tip, color)
                sp.take(bx)
    _datum_symbols(sh, sp, sorted(used - hung), h, r, color, k, font)
    return records


def _datum_symbols(sh, sp, letters, h, r, color="k", k=0.42, font=FONT):
    """One datum feature symbol per referenced letter, on a long visible edge, pointing away from the part."""
    edges = [e for e in _targets(sh, "edge") if e[3] > 12]
    for letter in letters:
        for _ in range(60):
            if not edges:
                return
            _, (x, y), (dx, dy), _ = r.choice(edges)
            for side in ((-dy, dx), (dy, -dx)):
                bx0, by0 = x + 1.6 * h * side[0], y + 1.6 * h * side[1]  # clear of the edge the triangle sits on
                cx, cy = x + 2.5 * h * side[0], y + 2.5 * h * side[1]
                box = (min(bx0, cx) - 0.7 * h, min(by0, cy) - 0.7 * h, max(bx0, cx) + 0.7 * h, max(by0, cy) + 0.7 * h)
                if box[0] > 12 and box[1] > 12 and box[2] < 408 and box[3] < 285 and not sp.ink(box):
                    sp.take(datum_symbol(sh.ax, x, y, letter, side, h, color, k, font))
                    break
            else:
                continue
            break


# ------------------------------------------------------------------------------------------------- 3D view sheets

PAINT = [(0.70, 0.62, 0.95), (0.98, 0.72, 0.86), (0.99, 0.80, 0.56), (0.80, 0.80, 0.80), (0.64, 0.85, 0.97),
         (0.74, 0.90, 0.74)]


def _split_big(P, T, longest):
    """Split triangles until no edge is longer than `longest`, so sorting by centre depth stays local."""
    P = list(P)
    out = []
    stack = [tuple(t) for t in T]
    while stack:
        a, b, c = stack.pop()
        pa, pb, pc = (np.asarray(P[k]) for k in (a, b, c))
        L = [np.linalg.norm(pb - pa), np.linalg.norm(pc - pb), np.linalg.norm(pa - pc)]
        if max(L) <= longest:
            out.append((a, b, c))
            continue
        k = int(np.argmax(L))  # halve the longest edge
        i, j, o = [(a, b, c), (b, c, a), (c, a, b)][k]
        P.append((np.asarray(P[i]) + np.asarray(P[j])) / 2)
        m = len(P) - 1
        stack += [(i, m, o), (m, j, o)]
    return np.array(P, float), np.array(out)


def iso_sheet(part, solid, title, r):
    """A sheet with one shaded isometric view of the part, a header and a caption, and no title block: the layout
    3D model-based (PMI) drawings use."""
    from matplotlib.collections import PolyCollection

    from .sheet import A3, Placed, Sheet, View
    sh = Sheet("std")
    n = np.array([r.choice((1, -1)), r.choice((1, -1)), r.uniform(0.75, 1.3)])
    n /= np.linalg.norm(n)
    vx = np.cross([0.0, 0.0, 1.0], n)
    vx /= np.linalg.norm(vx)
    view = View(n, vx)
    bb = solid.val().BoundingBox()
    box = [(x, y, z) for x in (bb.xmin, bb.xmax) for y in (bb.ymin, bb.ymax) for z in (bb.zmin, bb.zmax)]
    uv = [view.uv(c) for c in box]
    du = max(u for u, _ in uv) - min(u for u, _ in uv)
    dv = max(v for _, v in uv) - min(v for _, v in uv)
    s = min(r.uniform(0.4, 0.58) * A3[0] / du, r.uniform(0.48, 0.66) * A3[1] / dv)
    ox = A3[0] / 2 - s * du / 2 + r.uniform(-35, 35)
    oy = A3[1] / 2 - s * dv / 2 + r.uniform(-18, 8)
    pl = Placed(view, box, ox, oy, s)
    sh.iso_axes = [tuple(np.array(pl(np.eye(3)[k])) - np.array(pl((0, 0, 0)))) for k in range(3)]

    verts, tris = solid.val().tessellate(0.15, 0.3)
    P, T = _split_big(np.array([[p.x, p.y, p.z] for p in verts]), np.array(tris), 0.06 * max(du, dv))
    N = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    keep = N @ n > 1e-6  # faces turned away from the viewer are hidden
    T, N = T[keep], N[keep]
    order = np.argsort(P[T].mean(1) @ n)  # far to near
    light = n + 0.5 * view.vy - 0.35 * vx
    light /= np.linalg.norm(light)
    base = np.array(r.choice(PAINT))
    shade = (0.6 + 0.4 * np.clip(N @ light, 0, 1))[:, None] * base
    xy = np.stack([pl.ox + s * (P @ vx - pl.u0), pl.oy + s * (P @ view.vy - pl.v0)], -1)
    polys = xy[T][order]
    sh.ax.add_collection(PolyCollection(polys, facecolors=shade[order], edgecolors=shade[order], linewidths=0.3,
                                        zorder=1))
    sh.view(pl, solid, hidden_lines=False)

    green = r.choice(["#1a8f1a", "#000000", "#1f3f9c"])
    sh.ax.text(16, A3[1] - 14, f"{title['title']}  {title.get('drawing_no') or ''}".strip(), fontsize=r.uniform(13, 18),
               color=green, va="top", family="DejaVu Sans")
    k = r.randint(1, 4)
    sh.ax.text(A3[0] / 2, 20, f"{title['title'].title()} - View {r.randint(1, k)} (of {k})", fontsize=8.5,
               color=green, ha="center", family="DejaVu Sans")
    if title.get("revision"):
        sh.ax.text(A3[0] - 14, 12, f"Rev {title['revision']}", fontsize=7, ha="right", family="DejaVu Sans")
    if title.get("material") and r.random() < 0.5:
        sh.notes(["NOTES:", "1. ALL DIMENSIONS IN mm.", f"2. MATERIAL: {title['material']}.",
                  f"3. {r.choice(('BREAK ALL SHARP EDGES 0.2 MAX.', 'REMOVE BURRS.', 'DO NOT SCALE DRAWING.'))}"],
                 x=16, y=r.uniform(60, 200))
    return sh


# --------------------------------------------------------------------------------------------------------- items

_SEED = {"train": 41_000_000, "test": 42_000_000}
BIG = 2000  # width of the full-size render that OCR and the tiles are cut from, as for the NIST sheets


def make_sheet(split, i):
    """One generated GD&T sheet: (image at 2000 px, answer records, family). Parts and title blocks come from the
    DimBench-RFQ generator. 60% are shaded 3D views with frames in the part's planes (the NIST layout), 40% are 2D
    orthographic drawings with the frames added on top."""
    import random

    from .parts import build, sample
    from .sheet import drawing
    from .tasks import _title
    r = random.Random(_SEED[split] + i)
    for _ in range(20):
        fam = r.choice(("block", "block", "shaft", "flange"))
        part = sample(fam, r)
        solid = build(part)
        title = _title(part, solid, r)
        gr = random.Random(r.random())
        if r.random() < 0.6:
            sh = iso_sheet(part, solid, title, r)
            records = add_frames(sh, gr, pmi=True)
            img = sh.image(None, width=BIG)
        else:
            projection = r.choice(("first", "third"))
            style = "din" if r.random() < 0.25 else "std"
            noise = random.Random(r.random()) if r.random() < 0.3 else None
            out = {}

            def extra(sh):
                out["records"] = add_frames(sh, gr)
                return sh.image(noise, width=BIG)

            img, _, _, _ = drawing(part, solid, title, projection, style=style, r=r,
                                   show_projection_text=r.random() < 0.5, noise=noise, extra=extra)
            records = out["records"]
        if records:
            return img, records, fam
    raise RuntimeError(f"no frame fitted on {split} {i}")
