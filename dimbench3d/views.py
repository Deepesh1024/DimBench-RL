"""Engineering drawings and isometric views computed from the B-rep with hidden-line removal.

The view outlines (visible and hidden edges) come from OpenCascade's HLR algorithm, so they are exactly
what the solid looks like. The dimensions are drawn from the part's parameters; a `wrong` dict can
replace the printed value of one dimension, which is how the mismatch task is built.

Layout is third-angle projection: top view above the front view, right view to the right of it.
"""
import io
import math

import cadquery as cq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from OCP.BRepLib import BRepLib
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from PIL import Image

# eye direction (towards the viewer) and the 2D x axis of each view
VIEWS = {
    "top": ((0, 0, 1), (1, 0, 0)),     # (u, v) = (x, y)
    "front": ((0, -1, 0), (1, 0, 0)),  # (u, v) = (x, z)
    "right": ((1, 0, 0), (0, 1, 0)),   # (u, v) = (y, z)
    "iso": ((1, -1, 1), (1, 1, 0)),
}
SHEET = (420.0, 297.0)  # A3 in mm; the PNG is SHEET * PX
FS = 7.5                 # dimension text size in points at 100 dpi on an 11.2 in wide sheet


def fmt(v):
    return f"{v:g}"


def project(solid: cq.Workplane, view):
    """Visible and hidden 2D polylines of the solid seen from `view`."""
    n, vx = VIEWS[view]
    algo = HLRBRep_Algo()
    algo.Add(solid.val().wrapped)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*n), gp_Dir(*vx))))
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
                k = 2 if e.geomType() == "LINE" else 40
                pts = [e.positionAt(t / (k - 1)) for t in range(k)]
                lines.append([(p.x, p.y) for p in pts])
        out[name] = lines
    return out


def _bounds(lines):
    xs = [x for ln in lines for x, _ in ln]
    ys = [y for ln in lines for _, y in ln]
    return min(xs), min(ys), max(xs), max(ys)


class Sheet:
    def __init__(self, size_px=(1120, 792), title="PART", hard=False):
        self.fig = plt.figure(figsize=(size_px[0] / 100, size_px[1] / 100), dpi=100)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, SHEET[0])
        self.ax.set_ylim(0, SHEET[1])
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.fig.patch.set_facecolor("#fbfaf5" if hard else "white")
        self.lw = 0.9
        ax = self.ax
        ax.add_patch(plt.Rectangle((8, 8), SHEET[0] - 16, SHEET[1] - 16, fill=False, lw=1.4))
        # title block
        tx, ty = SHEET[0] - 128, 8
        ax.add_patch(plt.Rectangle((tx, ty), 120, 34, fill=False, lw=1.0))
        ax.plot([tx, tx + 120], [ty + 17, ty + 17], "k-", lw=0.6)
        ax.text(tx + 3, ty + 25, title, fontsize=9, weight="bold", va="center")
        ax.text(tx + 3, ty + 9, "UNITS: mm    THIRD ANGLE PROJECTION    DO NOT SCALE", fontsize=5.5, va="center")

    def lines(self, lines, ox, oy, s, hidden=False):
        for ln in lines:
            xs = [ox + x * s for x, _ in ln]
            ys = [oy + y * s for _, y in ln]
            self.ax.plot(xs, ys, color="k", lw=0.5 if hidden else self.lw,
                         ls=(0, (3, 2)) if hidden else "-", solid_capstyle="round")

    def hdim(self, x1, x2, y, ydim, text):
        """Horizontal dimension between sheet points x1, x2 measured from features at height y."""
        ax = self.ax
        sgn = 1 if ydim > y else -1
        for x in (x1, x2):
            ax.plot([x, x], [y + sgn * 1.5, ydim + sgn * 1.5], "k-", lw=0.35)
        ax.annotate("", (x1, ydim), (x2, ydim), arrowprops=dict(arrowstyle="<|-|>", lw=0.4, color="k",
                                                                mutation_scale=5, shrinkA=0, shrinkB=0))
        ax.text((x1 + x2) / 2, ydim + 1.2, text, fontsize=FS, ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.3))

    def vdim(self, y1, y2, x, xdim, text):
        ax = self.ax
        sgn = 1 if xdim > x else -1
        for y in (y1, y2):
            ax.plot([x + sgn * 1.5, xdim + sgn * 1.5], [y, y], "k-", lw=0.35)
        ax.annotate("", (xdim, y1), (xdim, y2), arrowprops=dict(arrowstyle="<|-|>", lw=0.4, color="k",
                                                                mutation_scale=5, shrinkA=0, shrinkB=0))
        ax.text(xdim - 1.2, (y1 + y2) / 2, text, fontsize=FS, ha="right", va="center", rotation=90,
                bbox=dict(fc="white", ec="none", pad=0.3))

    def leader(self, x, y, tx, ty, text):
        self.ax.annotate(text, (x, y), (tx, ty), fontsize=FS, ha="left", va="center",
                         arrowprops=dict(arrowstyle="-|>", lw=0.4, color="k", mutation_scale=5, shrinkA=0),
                         bbox=dict(fc="white", ec="none", pad=0.3))

    def note(self, x, y, text, size=6.5):
        self.ax.text(x, y, text, fontsize=size, va="top", ha="left", family="monospace")

    def image(self):
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=100, facecolor=self.fig.get_facecolor())
        plt.close(self.fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def dimensions(part):
    """Every printed dimension: key -> value. The mismatch task changes one of these."""
    p, d = part.p, {"L": part.L, "W": part.W, "H": part.H}
    for i, g in enumerate(part.holes):
        xs = sorted({a for a, _ in g.centres})
        bs = sorted({b for _, b in g.centres})
        d[f"h{i}_d"] = g.d
        d[f"h{i}_x1"] = xs[0]
        if len(xs) > 1:
            d[f"h{i}_px"] = xs[1] - xs[0]
        d[f"h{i}_b1"] = bs[0]
        if len(bs) > 1:
            d[f"h{i}_pb"] = bs[1] - bs[0]
        if not g.through:
            d[f"h{i}_depth"] = g.depth
        if g.cbore_d:
            d[f"h{i}_cd"], d[f"h{i}_cdep"] = g.cbore_d, g.cbore_depth
    if part.family == "plate" and p.get("pocket"):
        x0, y0, pl, pw, pd = p["pocket"]
        d.update(pk_x=x0, pk_y=y0, pk_l=pl, pk_w=pw, pk_d=pd)
    if part.family == "bracket":
        d.update(t1=p["t1"], t2=p["t2"])
    if part.family == "stepped":
        d.update(sl=p["sl"], sh=p["sh"])
    return d


def drawing(part, solid, wrong=None, hard=False, size_px=(1120, 792)):
    """Three-view drawing with dimensions. `wrong` = {key: printed value} overrides one label."""
    dims = dimensions(part)
    shown = dict(dims, **(wrong or {}))
    t = lambda k: fmt(shown[k])  # noqa: E731
    L, W, H = part.L, part.W, part.H
    sh = Sheet(size_px, title=f"{part.family.upper()} - DB3D", hard=hard)

    # scale so that front + right fit across and front + top fit up the sheet
    gap = 36
    ox, oy = 50, 54
    s = min((SHEET[0] - ox - gap - 30) / (L + W), (SHEET[1] - oy - gap - 52) / (W + H))                     # front view origin (model x=0, z=0)
    tox, toy = ox, oy + H * s + gap      # top view origin (x=0, y=0)
    rox, roy = ox + L * s + gap, oy      # right view origin (y=0, z=0)

    proj = {v: project(solid, v) for v in ("front", "top", "right")}
    for v, (vx, vy) in (("front", (ox, oy)), ("top", (tox, toy)), ("right", (rox, roy))):
        sh.lines(proj[v]["hidden"], vx, vy, s, hidden=True)
        sh.lines(proj[v]["visible"], vx, vy, s)

    # overall size
    sh.hdim(tox, tox + L * s, toy + W * s, toy + W * s + 9, t("L"))
    sh.vdim(toy, toy + W * s, tox, tox - 9, t("W"))
    sh.vdim(oy, oy + H * s, ox, ox - 9, t("H"))

    notes = []
    p = part.p
    for i, g in enumerate(part.holes):
        xs = sorted({a for a, _ in g.centres})
        bs = sorted({b for _, b in g.centres})
        n = len(g.centres)
        if g.axis == "z":   # positions in the top view
            vx, vy, top_edge = tox, toy, toy + W * s
            sh.hdim(vx, vx + xs[0] * s, vy, vy - 7 - 0 * i, t(f"h{i}_x1"))
            if len(xs) > 1:
                sh.hdim(vx + xs[0] * s, vx + xs[1] * s, vy, vy - 7, t(f"h{i}_px"))
            sh.vdim(vy, vy + bs[0] * s, vx + L * s, vx + L * s + 9, t(f"h{i}_b1"))
            if len(bs) > 1:
                sh.vdim(vy + bs[0] * s, vy + bs[1] * s, vx + L * s, vx + L * s + 9, t(f"h{i}_pb"))
            a, b = g.centres[-1]
            cx, cy = vx + a * s + g.d / 2 * s * 0.7, vy + b * s + g.d / 2 * s * 0.7
        else:               # flange holes: positions in the front view (x, z)
            vx, vy = ox, oy
            sh.hdim(vx, vx + xs[0] * s, vy, vy - 8, t(f"h{i}_x1"))
            if len(xs) > 1:
                sh.hdim(vx + xs[0] * s, vx + xs[1] * s, vy, vy - 8, t(f"h{i}_px"))
            sh.vdim(vy, vy + bs[0] * s, vx + L * s, vx + L * s + 9, t(f"h{i}_b1"))
            if len(bs) > 1:
                sh.vdim(vy + bs[0] * s, vy + bs[1] * s, vx + L * s, vx + L * s + 9, t(f"h{i}_pb"))
            a, b = g.centres[-1]
            cx, cy = vx + a * s + g.d / 2 * s * 0.7, vy + b * s + g.d / 2 * s * 0.7
        call = f"{n}X " if n > 1 else ""
        call += f"Ø{t(f'h{i}_d')} "
        if g.through:
            call += "THRU"
        else:
            call += f"x {t(f'h{i}_depth')} DEEP"
        if g.cbore_d:
            call += f"\nCBORE Ø{t(f'h{i}_cd')} x {t(f'h{i}_cdep')} DEEP"
        lx = min(cx + 16 + 10 * i, SHEET[0] - 70)
        sh.leader(cx, cy, lx, cy + 12 + 8 * i, call)

    if part.family == "plate" and p.get("pocket"):
        x0, y0, pl, pw, pd = p["pocket"]
        sh.hdim(tox + x0 * s, tox + (x0 + pl) * s, toy + (y0 + pw) * s, toy + W * s + 3, t("pk_l"))
        cx, cy = tox + (x0 + pl * 0.6) * s, toy + (y0 + pw * 0.5) * s
        sh.leader(cx, cy, cx + 22, cy - 4, f"POCKET {t('pk_w')} WIDE x {t('pk_d')} DEEP")
        notes.append(f"POCKET CORNER AT X {t('pk_x')}, Y {t('pk_y')} FROM DATUM CORNER (X0 Y0)")
    if part.family == "bracket":
        sh.vdim(roy, roy + p["t1"] * s, rox + W * s, rox + W * s + 9, t("t1"))
        sh.hdim(rox + (W - p["t2"]) * s, rox + W * s, roy + H * s, roy + H * s + 8, t("t2"))
    if part.family == "stepped":
        sh.hdim(ox + (L - p["sl"]) * s, ox + L * s, oy + H * s, oy + H * s + 8, t("sl"))
        sh.vdim(oy + (H - p["sh"]) * s, oy + H * s, ox + L * s, ox + L * s + 9, t("sh"))

    sh.note(16, SHEET[1] - 14, "NOTES:\n1. DATUM CORNER X0 Y0 Z0 IS THE FRONT-LEFT-BOTTOM CORNER.\n"
            "2. REMOVE BURRS AND SHARP EDGES." + ("\n3. " + notes[0] if notes else ""))
    return sh.image()


def iso(solid, size_px=(360, 300), label=None):
    """Isometric line view with hidden lines removed."""
    pr = project(solid, "iso")["visible"]
    x0, y0, x1, y1 = _bounds(pr)
    fig = plt.figure(figsize=(size_px[0] / 100, size_px[1] / 100), dpi=100)
    ax = fig.add_axes((0.04, 0.04, 0.92, 0.84 if label else 0.92))
    for ln in pr:
        ax.plot([x for x, _ in ln], [y for _, y in ln], "k-", lw=0.8)
    pad = 0.05 * max(x1 - x0, y1 - y0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    if label:
        fig.text(0.5, 0.95, label, ha="center", va="top", fontsize=12, weight="bold")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def shaded(solid, size_px=(520, 420), label=None, ss=2):
    """Shaded isometric render: a small z-buffer rasteriser plus the HLR visible edges on top."""
    import numpy as np
    from PIL import ImageDraw

    n = np.array(VIEWS["iso"][0], float)
    n /= np.linalg.norm(n)
    vx = np.array(VIEWS["iso"][1], float)
    vx /= np.linalg.norm(vx)
    vy = np.cross(n, vx)
    verts, tris = solid.val().tessellate(0.05, 0.2)
    V = np.array([[p.x, p.y, p.z] for p in verts])
    T = np.array(tris)
    P = np.stack([V @ vx, V @ vy, V @ n], 1)

    W, H = size_px[0] * ss, size_px[1] * ss
    top = 40 * ss if label else 10 * ss
    u0, v0, u1, v1 = P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()
    k = min((W - 20 * ss) / (u1 - u0), (H - top - 10 * ss) / (v1 - v0))
    ou = (W - k * (u1 - u0)) / 2 - k * u0
    ovv = top + (H - top - k * (v1 - v0)) / 2 + k * v1
    X, Y = ou + k * P[:, 0], ovv - k * P[:, 1]

    img = np.full((H, W, 3), 255.0)
    zb = np.full((H, W), -np.inf)
    light = np.array([0.35, -0.55, 0.9])
    light /= np.linalg.norm(light)
    base = np.array([150.0, 165.0, 185.0])
    for a, b, c in T:
        nn = np.cross(V[b] - V[a], V[c] - V[a])
        ln = np.linalg.norm(nn)
        if ln < 1e-12:
            continue
        nn /= ln
        col = base * (0.45 + 0.55 * abs(nn @ light)) + 25
        xs, ys = X[[a, b, c]], Y[[a, b, c]]
        x0, x1 = int(max(0, np.floor(xs.min()))), int(min(W - 1, np.ceil(xs.max())))
        y0, y1 = int(max(0, np.floor(ys.min()))), int(min(H - 1, np.ceil(ys.max())))
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(d) < 1e-9:
            continue
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * P[a, 2] + w1 * P[b, 2] + w2 * P[c, 2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (z > sub)
        sub[upd] = z[upd]
        img[y0:y1 + 1, x0:x1 + 1][upd] = col

    im = Image.fromarray(img.clip(0, 255).astype("uint8"))
    dr = ImageDraw.Draw(im)
    for ln in project(solid, "iso")["visible"]:
        pts = [(ou + k * x, ovv - k * y) for x, y in ln]
        dr.line(pts, fill=(31, 41, 55), width=max(1, ss))
    if label:
        from PIL import ImageFont
        from matplotlib import font_manager
        f = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 15 * ss)
        dr.text((W / 2, 8 * ss), label, fill="black", font=f, anchor="mt")
    return im.resize(size_px, Image.LANCZOS)
