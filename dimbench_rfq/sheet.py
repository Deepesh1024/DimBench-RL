"""RFQ-style drawings: first- or third-angle views from hidden-line removal, dimensions with tolerances and fits,
hole and thread callouts, and a title block.

Everything printed is recorded while it is drawn (`Sheet.dims`, `Sheet.callouts`), so the read tasks have an exact
answer key: the list of strings a careful reader would copy off the sheet.
"""
import io
import math
import random

import cadquery as cq
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from OCP.BRepLib import BRepLib
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from PIL import Image, ImageFilter

from .parts import THREADS

A3 = (420.0, 297.0)
PX = (1400, 990)
TB = (150.0, 58.0)  # title block size (mm), bottom right
FS = 7.0


def fmt(v):
    return f"{v:g}"


class View:
    """Orthographic view: eye direction n (towards the viewer), screen x axis vx, optional vertical flip."""

    def __init__(self, n, vx, flip=False):
        self.n, self.vx, self.flip = np.array(n, float), np.array(vx, float), flip
        self.vy = np.cross(self.n, self.vx)

    def uv(self, p):
        p = np.asarray(p, float)
        u, v = p @ self.vx, p @ self.vy
        return u, (-v if self.flip else v)

    def lines(self, solid):
        algo = HLRBRep_Algo()
        algo.Add(solid.val().wrapped)
        algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*self.n), gp_Dir(*self.vx))))
        algo.Update()
        algo.Hide()
        h = HLRBRep_HLRToShape(algo)
        out = {}
        for name, comps in (("visible", (h.VCompound(), h.OutLineVCompound())),
                            ("hidden", (h.HCompound(), h.OutLineHCompound()))):
            lines = []
            for c in comps:
                if c is None or c.IsNull():
                    continue
                BRepLib.BuildCurves3d_s(c, 1e-6)
                for e in cq.Shape.cast(c).Edges():
                    k = 2 if e.geomType() == "LINE" else 48
                    pts = [e.positionAt(t / (k - 1)) for t in range(k)]
                    lines.append([(q.x, -q.y if self.flip else q.y) for q in pts])
            out[name] = lines
        return out


class Placed:
    """A view placed on the sheet: model point -> sheet point."""

    def __init__(self, view, box, ox, oy, s):
        self.view, self.s, self.ox, self.oy = view, s, ox, oy
        uvs = [view.uv(c) for c in box]
        self.u0, self.v0 = min(u for u, _ in uvs), min(v for _, v in uvs)
        self.u1, self.v1 = max(u for u, _ in uvs), max(v for _, v in uvs)

    def __call__(self, p):
        u, v = self.view.uv(p)
        return self.ox + self.s * (u - self.u0), self.oy + self.s * (v - self.v0)

    @property
    def w(self):
        return (self.u1 - self.u0) * self.s

    @property
    def h(self):
        return (self.v1 - self.v0) * self.s

    def uvpt(self, u, v):
        return self.ox + self.s * (u - self.u0), self.oy + self.s * (v - self.v0)


class Sheet:
    def __init__(self, style="std"):
        self.style = style
        self.font = "DejaVu Sans Mono" if style == "din" else "DejaVu Sans"
        self.fig = plt.figure(figsize=(PX[0] / 100, PX[1] / 100), dpi=100)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, A3[0])
        self.ax.set_ylim(0, A3[1])
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.fig.patch.set_facecolor("#f6f3e8" if style == "din" else "white")
        self.ax.add_patch(plt.Rectangle((8, 8), A3[0] - 16, A3[1] - 16, fill=False, lw=1.3))
        self.dims, self.callouts = [], []
        self.edges, self.marks, self.boxes = [], [], []  # visible edges, centre marks, view boxes (sheet mm; gdt.py)

    # ------------------------------------------------------------------ geometry
    def view(self, placed, solid, hidden_lines=True):
        pr = placed.view.lines(solid)
        self.boxes.append((placed.ox, placed.oy, placed.ox + placed.w, placed.oy + placed.h))
        for hidden in ((True, False) if hidden_lines else (False,)):
            for ln in pr["hidden" if hidden else "visible"]:
                xs = [placed.ox + placed.s * (u - placed.u0) for u, _ in ln]
                ys = [placed.oy + placed.s * (v - placed.v0) for _, v in ln]
                if not hidden:
                    self.edges.append(list(zip(xs, ys)))
                self.ax.plot(xs, ys, color="k", lw=0.45 if hidden else 0.9, ls=(0, (3, 2)) if hidden else "-",
                             solid_capstyle="round")

    def thin(self, xs, ys, dashdot=False):
        self.ax.plot(xs, ys, color="k", lw=0.3, ls=(0, (8, 2, 1.5, 2)) if dashdot else "-")

    def centre_mark(self, x, y, r):
        self.marks.append((x, y, r))
        e = r + 1.5
        self.thin([x - e, x + e], [y, y], True)
        self.thin([x, x], [y - e, y + e], True)

    def arc(self, x, y, r, a0=0, a1=270):
        t = np.radians(np.linspace(a0, a1, 40))
        self.thin(x + r * np.cos(t), y + r * np.sin(t))

    # -------------------------------------------------------------- dimensions
    def _text(self, x, y, s, **kw):
        self.ax.text(x, y, s, fontsize=kw.pop("size", FS), family=self.font,
                     bbox=dict(fc=self.fig.get_facecolor(), ec="none", pad=0.25), **kw)

    def hdim(self, x1, x2, y, ydim, text):
        sgn = 1 if ydim > y else -1
        for x in (x1, x2):
            self.ax.plot([x, x], [y + sgn * 1.2, ydim + sgn * 1.5], "k-", lw=0.3)
        self.ax.annotate("", (x1, ydim), (x2, ydim), arrowprops=dict(arrowstyle="<|-|>", lw=0.35, color="k",
                                                                     mutation_scale=5, shrinkA=0, shrinkB=0))
        self._text((x1 + x2) / 2, ydim + 0.9, text, ha="center", va="bottom")
        self.dims.append(text)

    def vdim(self, y1, y2, x, xdim, text, side=None):
        sgn = 1 if xdim > x else -1
        if abs(xdim - x) > 0.1:
            for y in (y1, y2):
                self.ax.plot([x + sgn * 1.2, xdim + sgn * 1.5], [y, y], "k-", lw=0.3)
        self.ax.annotate("", (xdim, y1), (xdim, y2), arrowprops=dict(arrowstyle="<|-|>", lw=0.35, color="k",
                                                                     mutation_scale=5, shrinkA=0, shrinkB=0))
        self._text(xdim - 0.9, (y1 + y2) / 2, text, ha="right", va="center", rotation=90)
        self.dims.append(text)

    def leader(self, x, y, tx, ty, text):
        self.ax.annotate("", (x, y), (tx, ty), arrowprops=dict(arrowstyle="-|>", lw=0.35, color="k",
                                                               mutation_scale=5, shrinkA=0, shrinkB=0))
        self.ax.plot([tx, tx + 3 * (1 if tx >= x else -1)], [ty, ty], "k-", lw=0.35)
        self._text(tx + (4 if tx >= x else -4), ty, text, ha="left" if tx >= x else "right", va="center",
                   linespacing=1.25)
        self.callouts.extend(text.split("\n"))

    # ------------------------------------------------------------- title block
    def projection_symbol(self, x, y, first):
        """ISO 128 projection symbol: truncated cone and its end view."""
        k = 0.6

        def cone(cx):  # side view, small end towards the left
            self.ax.plot([cx - 5 * k, cx + 5 * k, cx + 5 * k, cx - 5 * k, cx - 5 * k],
                         [y - 2.2 * k, y - 4 * k, y + 4 * k, y + 2.2 * k, y - 2.2 * k], "k-", lw=0.6)
            self.thin([cx - 7 * k, cx + 7 * k], [y, y], True)

        def circles(cx):
            for rr in (4 * k, 2.2 * k):
                t = np.linspace(0, 2 * np.pi, 60)
                self.ax.plot(cx + rr * np.cos(t), y + rr * np.sin(t), "k-", lw=0.6)
            self.thin([cx - 6 * k, cx + 6 * k], [y, y], True)
            self.thin([cx, cx], [y - 6 * k, y + 6 * k], True)

        if first:   # cone on the left, its end view (seen from the small end) on the right
            cone(x), circles(x + 17 * k)
        else:       # end view on the left, on the side it is seen from
            circles(x), cone(x + 17 * k)

    def title_block(self, f, projection, show_projection_text, r=None):
        x0, y0 = A3[0] - 8 - TB[0], 8
        ax = self.ax
        r = r or random.Random(0)
        ax.add_patch(plt.Rectangle((x0, y0), TB[0], TB[1], fill=False, lw=1.0))
        din = self.style == "din"
        L = (lambda de, en: f"{de} / {en}") if din else (lambda de, en: en)
        date_str = f"{r.randint(2020, 2026)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"
        initials = f"{chr(r.randint(65, 90))}.{chr(r.randint(65, 90))}."
        rows = [  # (y from top, cells [(x offset, width, label, value, value size)])
            (0, [(0, 108, L("Benennung", "Title"), f["title"], 10), (108, 42, L("Format", "Size"), "A3", 7.5)]),
            (12, [(0, 108, L("Zeichnungsnr.", "Drawing no."), f["drawing_no"], 8),
                  (108, 22, L("Index", "Rev."), f["revision"], 8), (130, 20, L("Blatt", "Sheet"), "1/1", 7.5)]),
            (22, [(0, 108, L("Werkstoff", "Material"), f["material"], 8), (108, 42, L("Gezeichnet", "Drawn"), initials, 7.5)]),
            (32, [(0, 150, L("Oberfläche", "Finish"), f["finish"], 7.5)]),
            (42, [(0, 62, L("Allgemeintol.", "General tol."), f["general_tolerance"], 7.5),
                  (62, 30, L("Maßstab", "Scale"), f["scale"], 7.5), (92, 30, L("Masse", "Mass"), f["mass"], 7.5),
                  (122, 28, L("Datum", "Date"), date_str, 5.2)]),
        ]
        top = y0 + TB[1]
        heights = {0: 12, 12: 10, 22: 10, 32: 10, 42: 16}
        for yo, cells in rows:
            yt, h = top - yo, heights[yo]
            ax.plot([x0, x0 + TB[0]], [yt - h, yt - h], "k-", lw=0.5)
            for xo, w, lab, val, size in cells:
                if xo:
                    ax.plot([x0 + xo, x0 + xo], [yt, yt - h], "k-", lw=0.5)
                if lab:
                    ax.text(x0 + xo + 1.2, yt - 1.0, lab, fontsize=4.2 if (yo == 42 and xo == 122) else 4.6,
                            va="top", family=self.font, color="#333")
                if val:
                    vy = y0 + 9.8 if (yo == 42 and xo == 122) else yt - h + 1.6
                    ax.text(x0 + xo + 1.5, vy, val, fontsize=size, va="bottom", family=self.font,
                            weight="bold" if (yo == 0 and xo == 0) else "normal")
        ax.plot([x0 + 122, x0 + 150], [y0 + 9.2, y0 + 9.2], "k-", lw=0.4)
        self.projection_symbol(x0 + 129, y0 + 4.6, projection == "first")
        if show_projection_text:
            ax.text(x0 + 1.5, y0 - 0.2 + TB[1] + 1.5, f"{projection.upper()} ANGLE PROJECTION    UNITS: mm",
                    fontsize=5.5, family=self.font, va="bottom")

    def notes(self, lines, x=16, y=58):
        self.ax.text(x, y, "\n".join(lines), fontsize=6, va="top", ha="left", family=self.font, linespacing=1.35)

    def image(self, noise=None, width=None, close=True):
        """The sheet as an RGB image, PX[0] wide unless `width` is given (GD&T items also keep a 2000 px render)."""
        buf = io.BytesIO()
        k = (width or PX[0]) / PX[0]
        self.fig.savefig(buf, format="png", dpi=100 * k, facecolor=self.fig.get_facecolor())
        if close:
            plt.close(self.fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        if noise is not None:  # a scanned print: slight skew, blur and JPEG
            img = img.rotate(noise.uniform(-0.8, 0.8), resample=Image.BICUBIC, fillcolor=(246, 243, 232))
            img = img.filter(ImageFilter.GaussianBlur(noise.uniform(0.3, 0.7) * k))
            b = io.BytesIO()
            img.save(b, format="JPEG", quality=noise.randint(45, 75))
            b.seek(0)
            img = Image.open(b).convert("RGB")
        return img


# ---------------------------------------------------------------------------------------------- callouts

def hole_callout(g, tol=None):
    n = len(g.centres)
    pre = f"{n}X " if n > 1 else ""
    if g.kind == "tapped":
        cls = "6H"
        depth = "THRU" if g.depth is None else f"x {fmt(g.thread_depth)} DEEP"
        return f"{pre}{g.thread}-{cls} {depth}"
    fit = f" {g.fit}" if g.fit else ""
    depth = "THRU" if g.depth is None else f"x {fmt(g.depth)} DEEP"
    s = f"{pre}Ø{fmt(g.dia)}{fit} {depth}"
    if g.kind == "cbore":
        s += f"\nCBORE Ø{fmt(g.cbore[0])} x {fmt(g.cbore[1])} DEEP"
    if g.kind == "csink":
        s += f"\nCSK Ø{fmt(g.csink)} x 90°"
    if g.pcd:
        s += f" EQ SP\nON PCD Ø{fmt(g.pcd)}"
    return s


def _scale_label(s):
    std = [(5, "5:1"), (2, "2:1"), (1, "1:1"), (0.5, "1:2"), (0.2, "1:5")]
    return min(std, key=lambda t: abs(math.log(s / t[0])))[1]


# ------------------------------------------------------------------------------------------------- layouts

AREA = (40, 70, 405, 286)  # x0, y0, x1, y1 for views and their dimensions


def _tol(r, p_tol=0.25):
    return r.choice(("±0.05", "±0.1", "±0.2")) if r.random() < p_tol else ""


def draw_block(part, solid, title, projection, style, r, show_projection_text):
    p, sh = part.p, Sheet(style)
    L, W, H = p["L"], p["W"], p["H"]
    first = projection == "first"
    ng = len(part.holes) + (1 if p["pocket"] else 0)
    gap = 18 + 7 * ng
    rcol = 12 + 10 * ng
    s = min((AREA[2] - AREA[0] - gap - 20 - rcol - 55) / (L + W), (AREA[3] - AREA[1] - gap - 30) / (W + H))
    s = math.floor(s * 20) / 20
    front_v = View((0, -1, 0), (1, 0, 0))
    top_v = View((0, 0, 1), (1, 0, 0), flip=first)
    side_v = View((-1, 0, 0), (0, -1, 0)) if first else View((1, 0, 0), (0, 1, 0))
    box = [(x, y, z) for x in (0, L) for y in (0, W) for z in (0, H)]
    ox = AREA[0] + 14
    if first:   # front on top, plan view below it, view from the left to the right of the front view
        top = Placed(top_v, box, ox, AREA[1] + 14, s)
        front = Placed(front_v, box, ox, top.oy + W * s + gap, s)
    else:       # plan view above the front view, view from the right to the right of the front view
        front = Placed(front_v, box, ox, AREA[1] + 14, s)
        top = Placed(top_v, box, ox, front.oy + H * s + gap, s)
    side = Placed(side_v, box, ox + L * s + gap, front.oy, s)
    for pl in (front, top, side):
        sh.view(pl, solid)

    out = 1 if not first else -1                 # direction from the plan view away from the front view
    near_y = top.oy if not first else top.oy + top.h   # plan-view edge next to the front view
    far_y = top.oy + top.h if not first else top.oy
    t = _tol(r)
    sh.hdim(top.ox, top.ox + top.w, far_y, far_y + out * 18, f"{fmt(L)} {t}" if t else fmt(L))
    tw = _tol(r)
    sh.vdim(top.oy, top.oy + top.h, top.ox, top.ox - 10, f"{fmt(W)} {tw}" if tw else fmt(W))
    sh.vdim(front.oy, front.oy + front.h, front.ox, front.ox - 10, fmt(H))
    xr = top.ox + top.w

    row = 0
    for i, g in enumerate(part.holes):
        xs = sorted({a for a, _ in g.centres})
        ys = sorted({b for _, b in g.centres})
        y_row = near_y - out * (7 + 7 * row)
        x0s = top((xs[0], 0, H))[0]
        sh.hdim(top.ox, x0s, near_y, y_row, fmt(xs[0]))
        if len(xs) > 1:
            sh.hdim(x0s, top((xs[1], 0, H))[0], near_y, y_row, fmt(xs[1] - xs[0]))
        xd = xr + 9 + 10 * row
        p0, p1 = top((0, 0, H)), top((0, ys[0], H))
        sh.vdim(p0[1], p1[1], xr, xd, fmt(ys[0]))
        if len(ys) > 1:
            sh.vdim(p1[1], top((0, ys[1], H))[1], xr, xd, fmt(ys[1] - ys[0]))
        for a, b in g.centres:
            cx, cy = top((a, b, H))
            sh.centre_mark(cx, cy, (g.cbore[0] if g.cbore else g.csink or g.dia) / 2 * s)
            if g.kind == "tapped":
                sh.arc(cx, cy, int(g.thread[1:].split("x")[0]) / 2 * s)
        a, b = max(g.centres)
        cx, cy = top((a, b, H))
        tx = xr + 12 + 10 * ng
        ty = (top.oy + top.h - 6 - 15 * row) if not first else (top.oy + top.h - 6 - 15 * row)
        sh.leader(cx + g.dia / 2 * s * 0.7, cy + g.dia / 2 * s * 0.7, tx, ty, hole_callout(g))
        row += 1

    if p["pocket"]:
        x0, y0, pl, pw, pd = p["pocket"]
        y_row = near_y - out * (7 + 7 * row)
        a = top((x0, 0, H))[0]
        sh.hdim(top.ox, a, near_y, y_row, fmt(x0))
        sh.hdim(a, top((x0 + pl, 0, H))[0], near_y, y_row, fmt(pl))
        xd = xr + 9 + 10 * row
        q0, q1, q2 = top((0, 0, H))[1], top((0, y0, H))[1], top((0, y0 + pw, H))[1]
        sh.vdim(q0, q1, xr, xd, fmt(y0))
        sh.vdim(q1, q2, xr, xd, fmt(pw))
        fr = front((L, 0, H))
        sh.vdim(front((L, 0, H - pd))[1], fr[1], fr[0], fr[0] + 8, fmt(pd))
        row += 1
    if p["chamfer"]:
        c = top((L, W, H)) if not first else top((L, W, H))
        sh.leader(c[0] - 0.3, c[1] - 0.3 * out, c[0] + 8, c[1] + out * 8, f"4X C{fmt(p['chamfer'])}")
    return sh, s


def draw_shaft(part, solid, title, projection, style, r, show_projection_text):
    p, sh = part.p, Sheet(style)
    first = projection == "first"
    Ltot, R = sum(p["lens"]), max(p["dias"]) / 2
    rows_above = (2 if p["groove"] else 0) + (2 if p["cross"] else 0) + (1 if p["thread"] else 0)
    gap = 30
    s = min((AREA[2] - AREA[0] - 70 - gap) / (Ltot + 2 * R), (AREA[3] - AREA[1] - 50 - 8 * rows_above - 24) / (2 * R))
    s = min(math.floor(s * 20) / 20, 6)
    box = [(x, y, z) for x in (0, Ltot) for y in (-R, R) for z in (-R, R)]
    front = Placed(View((0, -1, 0), (1, 0, 0)), box, AREA[0] + 24, AREA[1] + 42, s)
    end_v = View((-1, 0, 0), (0, -1, 0)) if first else View((1, 0, 0), (0, 1, 0))
    end = Placed(end_v, box, front.ox + front.w + gap, front.oy, s)
    sh.view(front, solid)
    sh.view(end, solid)
    ya = front((0, 0, 0))[1]
    sh.thin([front.ox - 4, front.ox + front.w + 4], [ya, ya], True)
    ec = end((0, 0, 0))
    sh.centre_mark(ec[0], ec[1], R * s)

    # diameters and segment lengths
    x = 0
    bottom = front.oy
    for k, (d, l, tol) in enumerate(zip(p["dias"], p["lens"], p["tols"])):
        avoid = [v for v in ((p["groove"] or (None, None))[1], (p["cross"] or (None, None))[1]) if v is not None]
        xm = x + l * 0.5
        if any(abs(xm - v) < 4 for v in avoid):
            xm = x + l * 0.25
        is_thread = p["thread"] and p["thread"][0] == k
        if not is_thread:
            a, b = front((xm, 0, -d / 2)), front((xm, 0, d / 2))
            sh.vdim(a[1], b[1], a[0], a[0], f"Ø{fmt(d)}{' ' + tol if tol else ''}")
        sh.hdim(front((x, 0, 0))[0], front((x + l, 0, 0))[0], front((x, 0, -d / 2))[1], bottom - 8, fmt(l))
        x += l
    sh.hdim(front.ox, front.ox + front.w, front((0, 0, -p["dias"][0] / 2))[1], bottom - 17, fmt(Ltot))

    top_y = front.oy + front.h
    row = 1
    if p["thread"]:
        k, spec, tl = p["thread"]
        d = p["dias"][k]
        pitch = float(spec.split("x")[1])
        minor = d - 1.2269 * pitch
        x0, x1 = (0, tl) if k == 0 else (Ltot - tl, Ltot)
        for zz in (minor / 2, -minor / 2):
            a, b = front((x0, 0, zz)), front((x1, 0, zz))
            sh.thin([a[0], b[0]], [a[1], b[1]])
        xe = x1 if k == 0 else x0
        a, b = front((xe, 0, -d / 2)), front((xe, 0, d / 2))
        sh.ax.plot([a[0], b[0]], [a[1], b[1]], "k-", lw=0.9)
        e0, e1 = front((x0, 0, d / 2)), front((x1, 0, d / 2))
        sh.hdim(e0[0], e1[0], e0[1], top_y + 8 * row, fmt(tl))
        row += 1
        c = front(((x0 + x1) / 2, 0, -d / 2))
        sh.leader(c[0], c[1], c[0] + (12 if k else -12), bottom - 27, f"{spec}-6g")
    if p["groove"]:
        k, gx, w, gd = p["groove"]
        a, b = front((gx, 0, p["dias"][k] / 2)), front((gx + w, 0, p["dias"][k] / 2))
        sh.hdim(a[0], b[0], a[1], top_y + 8 * row, fmt(w))
        sh.hdim(front.ox, a[0], front((0, 0, p["dias"][0] / 2))[1], top_y + 8 * (row + 1), fmt(gx))
        row += 2
        c = front((gx + w / 2, 0, -gd / 2))
        sh.leader(c[0], c[1], c[0] + 10, bottom - 35, f"GROOVE Ø{fmt(gd)}")
    if p["cross"]:
        k, cx, cd = p["cross"]
        a = front((cx, 0, p["dias"][k] / 2))
        sh.hdim(front.ox, a[0], front((0, 0, p["dias"][0] / 2))[1], top_y + 8 * row, fmt(cx))
        row += 1
        c = front((cx + cd / 2, 0, cd / 2))
        sh.leader(c[0], c[1], c[0] + 12, top_y + 8 * row + 6, f"Ø{fmt(cd)} THRU")
    if p["chamfer"]:
        c = front((0, 0, p["dias"][0] / 2))
        sh.leader(c[0] + 0.2, c[1] - 0.2, c[0] - 8, c[1] + 10, f"2X C{fmt(p['chamfer'])}")
    return sh, s


def draw_flange(part, solid, title, projection, style, r, show_projection_text):
    p, sh = part.p, Sheet(style)
    first = projection == "first"
    D, T = p["D"], p["T"]
    hh = p["hub"][1] if p["hub"] else 0
    Ht = T + hh
    gap = 34
    s = min((AREA[2] - AREA[0] - 120) / D, (AREA[3] - AREA[1] - gap - 40) / (D + Ht))
    s = math.floor(s * 20) / 20
    box = [(x, y, z) for x in (-D / 2, D / 2) for y in (-D / 2, D / 2) for z in (0, Ht)]
    front_v, top_v = View((0, -1, 0), (1, 0, 0)), View((0, 0, 1), (1, 0, 0), flip=first)
    ox = AREA[0] + 40
    if first:
        top = Placed(top_v, box, ox, AREA[1] + 10, s)
        front = Placed(front_v, box, ox, top.oy + top.h + gap, s)
    else:
        front = Placed(front_v, box, ox, AREA[1] + 20, s)
        top = Placed(top_v, box, ox, front.oy + front.h + gap, s)
    sh.view(front, solid)
    sh.view(top, solid)
    c = top((0, 0, Ht))
    sh.centre_mark(c[0], c[1], D / 2 * s)
    xa = front((0, 0, 0))[0]
    sh.thin([xa, xa], [front.oy - 4, front.oy + front.h + 4], True)
    bolt, bore = part.holes
    t = np.linspace(0, 2 * np.pi, 120)
    sh.thin(c[0] + bolt.pcd / 2 * s * np.cos(t), c[1] + bolt.pcd / 2 * s * np.sin(t), True)

    a, b = front((-D / 2, 0, 0)), front((D / 2, 0, 0))
    sh.hdim(a[0], b[0], a[1], front.oy - 9, f"Ø{fmt(D)}")
    a, b = front((D / 2, 0, 0)), front((D / 2, 0, T))
    sh.vdim(a[1], b[1], a[0], a[0] + 9, fmt(T))
    if p["hub"]:
        hd = p["hub"][0]
        a, b = front((-hd / 2, 0, Ht)), front((hd / 2, 0, Ht))
        sh.hdim(a[0], b[0], a[1], a[1] + 8, f"Ø{fmt(hd)}")
        a, b = front((hd / 2, 0, T)), front((hd / 2, 0, Ht))
        sh.vdim(a[1], b[1], front((D / 2, 0, 0))[0], front((D / 2, 0, 0))[0] + 9, fmt(hh))
    x, y = bolt.centres[0]
    hx, hy = top((x, y, T))
    tx = top.ox + top.w + 14
    sh.leader(hx + bolt.dia / 2 * s * 0.7, hy + bolt.dia / 2 * s * 0.7, tx, top.oy + top.h * 0.8, hole_callout(bolt))
    sh.leader(c[0] + bore.dia / 2 * s * 0.7, c[1] - bore.dia / 2 * s * 0.7, tx, top.oy + top.h * 0.35, hole_callout(bore))
    for x, y in bolt.centres:
        hx, hy = top((x, y, T))
        sh.centre_mark(hx, hy, bolt.dia / 2 * s)
    if p["chamfer"]:
        a = front((-D / 2, 0, T))
        sh.leader(a[0] + 0.3, a[1] - 0.3, a[0] - 10, a[1] + 10, f"C{fmt(p['chamfer'])}")
    return sh, s


DRAW = {"block": draw_block, "shaft": draw_shaft, "flange": draw_flange}


def drawing(part, solid, title, projection, style="std", r=None, show_projection_text=True, noise=None, extra=None):
    """Draw the part. Returns (image, printed dimension strings, printed callout lines, title fields).

    extra(sheet), if given, runs on the finished sheet before it is rendered and its result replaces the image:
    gdt.py uses it to add feature control frames and render the sheet at two sizes."""
    r = r or random.Random(0)
    sh, s = DRAW[part.family](part, solid, title, projection, style, r, show_projection_text)
    title = dict(title, scale=_scale_label(s))
    sh.title_block(title, projection, show_projection_text and style != "din", r=r)
    raw_notes = ["ALL DIMENSIONS IN mm.", "BREAK ALL SHARP EDGES 0.2 MAX."]
    if title.get("roughness"):
        raw_notes.append(f"SURFACE ROUGHNESS {title['roughness']} UNLESS STATED.")
    if title.get("general_tolerance"):
        raw_notes.append(f"TOLERANCES PER {title['general_tolerance']} UNLESS STATED.")
    raw_notes.append(r.choice(("REMOVE BURRS.", "PART MARKING IN THIS REGION.", "DO NOT SCALE DRAWING.")))
    sh.notes(["NOTES:"] + [f"{idx}. {line}" for idx, line in enumerate(raw_notes, 1)])
    if extra:
        return extra(sh), list(sh.dims), list(sh.callouts), title
    return sh.image(noise), list(sh.dims), list(sh.callouts), title
