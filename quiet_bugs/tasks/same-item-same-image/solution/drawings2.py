"""Generator v2: harder synthetic drawings whose answers are still known exactly.

Compared with v1 (drawings.py): a front view and a side view, a grid of holes (1-3 rows) that is not
symmetric on the plate, an optional large bore, corner fillets, a GD&T position frame, datum symbols,
a title block with a general-tolerance table, notes, and a border. Twelve question types, including
ones that need two or three steps (pitch spans, edge distances, right margin, a diagonal by Pythagoras)
and ones that need two parts of the sheet (general tolerance applied to an untoleranced dimension,
thickness from the side view).

  train / test : chain dimensions, +/- and +a/-b tolerances, clean render
  hard         : unseen style - ordinate (baseline) dimensions, limit tolerances (12.15 / 11.95),
                 up to 3 rows x 6 columns, more notes, a revision table, and a scanned look
                 (slight rotation, blur, noise, JPEG, tinted paper)

Still synthetic: rectangular plates only, no sections, no threads. Not a claim about real drawings.
"""
import io
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROMPT = ("This is an engineering drawing of a plate with a front view and a side view. "
          "All dimensions are in mm. {q} Think step by step, then give only the number inside <answer></answer>.")
KINDS = ("width", "height", "thickness_max", "count", "hole_max", "hole_min", "position",
         "width_max", "span", "edge", "right_margin", "diag")
GROUP = {"width": "read", "height": "read", "position": "read", "count": "count",
         "hole_max": "tolerance", "hole_min": "tolerance", "thickness_max": "tolerance", "width_max": "tolerance",
         "span": "geometry", "edge": "geometry", "right_margin": "geometry", "diag": "geometry"}
_SEED = {"train": 11_000_000, "test": 12_000_000, "hard": 13_000_000}
SIZE = (1120, 792)  # A-series aspect ratio
X0, Y0, MAXW, MAXH = 190, 160, 500, 300  # front-view box on the sheet


def fmt(v):
    return f"{v:g}"


def decimals(v):
    s = fmt(v)
    return len(s.split(".")[1]) if "." in s else 0


def _font(size):
    return ImageFont.load_default(size=size)


class Sheet:
    def __init__(self, size, fsize):
        self.img = Image.new("RGB", size, "white")
        self.d = ImageDraw.Draw(self.img)
        self.f = _font(fsize)
        self.fs = fsize

    def width(self, s):
        """width of text where '@' is drawn as a diameter symbol"""
        return sum(self.f.getlength(p) for p in s.split("@")) + s.count("@") * (self.fs * 0.8 + 2)

    def text(self, x, y, s, anchor="mm"):
        """draw text; '@' becomes a diameter symbol. anchor: l/m/r + m"""
        w = self.width(s)
        x = {"l": x, "m": x - w / 2, "r": x - w}[anchor[0]]
        parts = s.split("@")
        for j, p in enumerate(parts):
            if j:
                r = self.fs * 0.32
                cx = x + r + 1
                self.d.ellipse((cx - r, y - r, cx + r, y + r), outline="black", width=1)
                self.d.line((cx - r - 1, y + r + 1, cx + r + 1, y - r - 1), fill="black", width=1)
                x += self.fs * 0.8 + 2
            if p:
                self.d.text((x, y), p, fill="black", font=self.f, anchor="lm")
                x += self.f.getlength(p)

    def vtext(self, x, y, s):
        """text rotated 90 degrees, centred on (x, y)"""
        w, h = int(self.width(s)) + 4, self.fs + 6
        t = Sheet((w, h), self.fs)
        t.text(w / 2, h / 2, s)
        r = t.img.rotate(90, expand=True)
        self.img.paste(r, (int(x - r.width / 2), int(y - r.height / 2)))

    def line(self, *xy, fill="black", width=1):
        self.d.line(xy, fill=fill, width=width)

    def arrow(self, x1, y1, x2, y2):
        self.line(x1, y1, x2, y2)
        for x, y, s in ((x1, y1, 1), (x2, y2, -1)):
            if y1 == y2:
                self.d.polygon([(x, y), (x + 7 * s, y - 3), (x + 7 * s, y + 3)], fill="black")
            else:
                self.d.polygon([(x, y), (x - 3, y + 7 * s), (x + 3, y + 7 * s)], fill="black")

    def hdim(self, xa, xb, y, yfrom, label):
        """horizontal dimension between x positions, extension lines down from yfrom"""
        for x in (xa, xb):
            self.line(x, yfrom + 3, x, y + 5, fill=(90, 90, 90))
        self.arrow(xa, y, xb, y)
        self.text((xa + xb) / 2, y - self.fs * 0.7, label)

    def vdim(self, ya, yb, x, xfrom, label):
        """vertical dimension, extension lines left from xfrom, label to the left of the line"""
        for y in (ya, yb):
            self.line(xfrom - 3, y, x - 5, y, fill=(90, 90, 90))
        self.arrow(x, ya, x, yb)
        self.text(x - 6, (ya + yb) / 2, label, anchor="rm")


def _sample(r, hard):
    """part geometry in mm; all values multiples of 0.5 so every route to an answer agrees"""
    half = lambda a, b: r.randint(int(2 * a), int(2 * b)) / 2
    rows = r.choice((1, 2, 2, 3) if hard else (1, 2, 2))
    cols = r.choice((2, 3, 4, 5, 6) if hard else (2, 3, 4, 5))
    D = half(4, 14)
    px = D + half(4, 22)
    py = D + half(4, 16)
    ex = D / 2 + half(3, 14)
    ey = D / 2 + half(3, 12)
    bore = r.random() < 0.5
    D2 = half(max(D + 6, 14), 34) if bore else 0
    gap = half(6, 20)
    right = half(4, 16) + D / 2 if not bore else gap + D2 + half(4, 12)
    W = ex + (cols - 1) * px + right
    top = half(3, 12) + D / 2
    H = ey + (rows - 1) * py + top
    if bore:
        H = max(H, D2 + 2 * half(4, 10))
    bx = ex + (cols - 1) * px + D / 2 + gap + D2 / 2 if bore else None
    return dict(rows=rows, cols=cols, D=D, px=px, py=py, ex=ex, ey=ey, W=W, H=H, bore=bore, D2=D2, bx=bx,
                fillet=r.choice((0, 0, 2, 3, 5)))


def make(split, i):
    r = random.Random(_SEED[split] + i)
    hard = split == "hard"
    fs = 14 if hard else 16
    for _ in range(200):  # resample until every dimension label fits its span
        g = _sample(r, hard)
        k = min(MAXW / g["W"], MAXH / g["H"]) * r.uniform(0.85, 1.0)
        if _fits(g, k, fs, hard):
            break
    else:
        raise RuntimeError(f"no layout for {split} {i}")
    rows, cols, D, px, py, ex, ey, W, H = (g[x] for x in ("rows", "cols", "D", "px", "py", "ex", "ey", "W", "H"))

    # tolerances and sheet data
    if hard or r.random() < 0.5:
        up = lo = r.choice((0.05, 0.1, 0.15, 0.2, 0.25))
    else:
        up, lo = r.choice((0.1, 0.15, 0.2, 0.3)), r.choice((0, 0.05, 0.1))
    gen = {0: r.choice((0.3, 0.5, 1.0)), 1: r.choice((0.1, 0.2, 0.3)), 2: r.choice((0.05, 0.1))}
    T, ttol = r.randint(6, 30) / 2, r.choice((0.1, 0.2, 0.3))
    ptol = r.choice((0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5))

    kind = r.choice(KINDS)
    while kind == "diag" and rows < 2:
        kind = r.choice(KINDS)
    n = rows * cols
    if hard:
        # The hard sheet prints only limits (D+up / D-lo), never the nominal D, so name the holes by the pattern
        # instead of by a size that is not on the drawing. The single large bore is never part of the pattern.
        many, one = "pattern holes", "pattern hole"
        count_q = "How many holes are in the hole pattern?"
    else:
        many, one = f"{fmt(D)} mm holes", f"{fmt(D)} mm hole"
        count_q = f"How many holes of nominal diameter {fmt(D)} mm does the plate have?"
    q, a = {
        "width": ("What is the overall width of the plate?", W),
        "height": ("What is the overall height of the plate?", H),
        "thickness_max": ("What is the maximum permitted plate thickness?", T + ttol),
        "count": (count_q, n),
        "hole_max": (f"What is the maximum permitted diameter of the {many}?", D + up),
        "hole_min": (f"What is the minimum permitted diameter of the {many}?", D - lo),
        "position": (f"What is the position tolerance of the {many}?", ptol),
        "width_max": ("What is the maximum permitted overall width of the plate?", W + gen[decimals(W)]),
        "span": (f"What is the centre distance between the bottom-left and bottom-right {many}?",
                 (cols - 1) * px),
        "edge": (f"What is the distance from the left edge of the plate to the nearest point on the bottom-left "
                 f"{one}?", ex - D / 2),
        "right_margin": (f"What is the distance from the centre of the bottom-right {one} to the right "
                         f"edge of the plate?", W - ex - (cols - 1) * px),
        "diag": (f"What is the centre distance between the bottom-left and top-right {many}? "
                 f"Round to 2 decimal places.", round(math.hypot((cols - 1) * px, (rows - 1) * py), 2)),
    }[kind]

    s = Sheet(SIZE, fs)
    x0, y0 = X0, Y0
    x1, y1 = x0 + W * k, y0 + H * k
    X = lambda mm: x0 + mm * k
    Y = lambda mm: y1 - mm * k  # mm measured up from the bottom edge
    sx = max(x1 + 150, 780)  # side view position
    _frame(s, r, hard)

    # front view
    rad = g["fillet"] * k
    if rad:
        s.d.rounded_rectangle((x0, y0, x1, y1), radius=rad, outline="black", width=2)
    else:
        s.d.rectangle((x0, y0, x1, y1), outline="black", width=2)
    centres = [(X(ex + j * px), Y(ey + i * py)) for i in range(rows) for j in range(cols)]
    for cx, cy in centres:
        _hole(s, cx, cy, D / 2 * k)
    if g["bore"]:
        _hole(s, X(g["bx"]), Y(H / 2), g["D2"] / 2 * k)

    # dimensions
    xs = [ex + j * px for j in range(cols)]
    ys = [ey + i * py for i in range(rows)]
    if not hard:  # chain dimensions
        s.hdim(x0, X(ex), y1 + 42, y1, fmt(ex))
        s.hdim(X(xs[0]), X(xs[1]), y1 + 42, y1, (f"{cols - 1}X " if cols > 2 else "") + fmt(px))
        if g["bore"]:
            s.hdim(x0, X(g["bx"]), y1 + 78, y1, fmt(g["bx"]))
        s.hdim(x0, x1, y1 + 114, y1, fmt(W))
        s.vdim(y1, Y(ey), x0 - 48, x0, fmt(ey))
        if rows > 1:
            s.vdim(Y(ys[0]), Y(ys[1]), x0 - 48, x0, (f"{rows - 1}X " if rows > 2 else "") + fmt(py))
        s.vdim(y1, y0, x0 - 112, x0, fmt(H))
        _datum(s, x0, y0 + 10, "A", "left")
        _datum(s, x1 - 14, y1, "B", "bottom")
    else:  # ordinate dimensions from the bottom-left corner
        ords = sorted({0, *xs, W} | ({g["bx"]} if g["bore"] else set()))
        for v in ords:
            s.line(X(v), y1 + 4, X(v), y1 + 30, fill=(90, 90, 90))
            s.vtext(X(v), y1 + 34 + s.width(fmt(v)) / 2, fmt(v))
        for v in sorted({0, *ys, H} | ({H / 2} if g["bore"] else set())):
            s.line(x0 - 4, Y(v), x0 - 30, Y(v), fill=(90, 90, 90))
            s.text(x0 - 34, Y(v), fmt(v), anchor="rm")

    # hole callout + GD&T frame, leader from the top-right hole of the pattern
    hx, hy = centres[-1]
    tol = (f"@{fmt(D + up)} / {fmt(D - lo)}" if hard else
           f"@{fmt(D)} ±{fmt(up)}" if up == lo else f"@{fmt(D)} +{fmt(up)} / {'-' if lo else ''}{fmt(lo)}")
    call = (f"{n}X " if kind != "count" else "") + tol + " THRU"
    ty = y0 - 44
    cw = max(s.width(call), s.width(f"@{fmt(ptol)}") + 3 * (fs + 8) + 16)
    tx = max(x0, min(hx - 20, min(sx - 40, 740 if hard else 10_000) - cw))
    s.line(hx + D / 2 * k * 0.7, hy - D / 2 * k * 0.7, tx - 4, ty + 6)
    s.text(tx, ty, call, anchor="lm")
    _gdt(s, tx, ty - 14 - (fs + 8), ptol, fs)  # frame above the callout, so the leader never crosses it
    if g["bore"]:
        bx, by, rr = X(g["bx"]), Y(H / 2), g["D2"] / 2 * k
        ly = min(by + rr + 18, y1 - 6)
        s.line(bx + rr * 0.7, by + rr * 0.7, x1 + 8, ly)
        s.text(x1 + 12, ly, f"@{fmt(g['D2'])} THRU", anchor="lm")
    if g["fillet"]:
        s.text(x0 + 4, y0 - 16, f"4X R{fmt(g['fillet'])}", anchor="lm")

    # side view (third-angle: to the right of the front view), thickness dimensioned above it
    tw = max(T * k, 6)
    s.d.rectangle((sx, y0, sx + tw, y1), outline="black", width=2)
    s.line(sx + tw / 2, y0 - 6, sx + tw / 2, y1 + 6, fill=(150, 150, 150))
    s.line(sx, y0 - 4, sx, y0 - 34, fill=(90, 90, 90))
    s.line(sx + tw, y0 - 4, sx + tw, y0 - 34, fill=(90, 90, 90))
    s.arrow(sx - 22, y0 - 28, sx, y0 - 28)
    s.arrow(sx + tw, y0 - 28, sx + tw + 22, y0 - 28)
    s.text(sx + tw / 2, y0 - 46, f"{fmt(T)} ±{fmt(ttol)}")

    _title(s, r, gen, hard)
    img = s.img
    if hard:
        img = _scan(img, r)
    return dict(image=img, question=PROMPT.format(q=q), answer=round(float(a), 3), kind=kind,
                group=GROUP[kind], meta=dict(g, k=round(k, 3), T=T, up=up, lo=lo, ptol=ptol, gen=gen))


def _fits(g, k, fs, hard):
    """reject layouts where labels would overlap or features would be too small to read"""
    f = _font(fs)
    lab = lambda s: f.getlength(s) + 12
    ok = g["D"] * k >= 7 and (g["px"] - g["D"]) * k >= 6 and (g["py"] - g["D"]) * k >= 6
    if g["bore"]:
        ok &= (g["bx"] - g["D2"] / 2 - (g["ex"] + (g["cols"] - 1) * g["px"] + g["D"] / 2)) * k >= 6
    if hard:
        xs = sorted({0, g["W"], *(g["ex"] + j * g["px"] for j in range(g["cols"]))} |
                    ({g["bx"]} if g["bore"] else set()))
        ys = sorted({0, g["H"], *(g["ey"] + i * g["py"] for i in range(g["rows"]))} |
                    ({g["H"] / 2} if g["bore"] else set()))
        ok &= all((b - a) * k >= fs + 4 for a, b in zip(xs, xs[1:]))
        ok &= all((b - a) * k >= fs + 4 for a, b in zip(ys, ys[1:]))
    else:
        ok &= g["ex"] * k >= lab(fmt(g["ex"])) and g["px"] * k >= lab(f"{g['cols'] - 1}X {fmt(g['px'])}")
        ok &= g["ey"] * k >= fs + 6 and (g["rows"] == 1 or g["py"] * k >= fs + 6)
        if g["bore"]:
            ok &= g["bx"] * k >= lab(fmt(g["bx"]))
    return ok


def _hole(s, cx, cy, rr):
    s.d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline="black", width=2)
    s.line(cx - rr - 5, cy, cx + rr + 5, cy, fill=(150, 150, 150))
    s.line(cx, cy - rr - 5, cx, cy + rr + 5, fill=(150, 150, 150))


def _datum(s, x, y, letter, side):
    b = s.fs + 6
    if side == "left":
        s.d.polygon([(x, y - 5), (x, y + 5), (x - 8, y)], fill="black")
        s.line(x - 8, y, x - 18, y)
        s.d.rectangle((x - 18 - b, y - b / 2, x - 18, y + b / 2), outline="black")
        s.text(x - 18 - b / 2, y, letter)
    else:
        s.d.polygon([(x - 5, y), (x + 5, y), (x, y + 8)], fill="black")
        s.line(x, y + 8, x, y + 12)
        s.d.rectangle((x - b / 2, y + 12, x + b / 2, y + 12 + b), outline="black")
        s.text(x, y + 12 + b / 2, letter)


def _gdt(s, x, y, ptol, fs):
    """feature control frame: [position | dia tol | A | B]"""
    h = fs + 8
    cells = [h + 4, s.width(f"@{fmt(ptol)}") + 12, h, h]
    cx = x
    for w in cells:
        s.d.rectangle((cx, y, cx + w, y + h), outline="black")
        cx += w
    m, rr = (x + cells[0] / 2, y + h / 2), h * 0.28
    s.d.ellipse((m[0] - rr, m[1] - rr, m[0] + rr, m[1] + rr), outline="black")
    s.line(m[0] - rr - 4, m[1], m[0] + rr + 4, m[1])
    s.line(m[0], m[1] - rr - 4, m[0], m[1] + rr + 4)
    s.text(x + cells[0] + cells[1] / 2, y + h / 2, f"@{fmt(ptol)}")
    s.text(x + cells[0] + cells[1] + h / 2, y + h / 2, "A")
    s.text(x + cells[0] + cells[1] + 1.5 * h, y + h / 2, "B")


def _frame(s, r, hard):
    w, h = SIZE
    s.d.rectangle((12, 12, w - 12, h - 12), outline="black", width=2)
    for j in range(1, 7):
        x = 12 + (w - 24) * j / 7
        s.line(x, 12, x, 22)
        s.text(x - (w - 24) / 14, 18, str(7 - j))
    if hard:  # revision table, top right
        x, y = w - 360, 30
        s.d.rectangle((x, y, w - 30, y + 66), outline="black")
        s.line(x, y + 22, w - 30, y + 22)
        s.line(x, y + 44, w - 30, y + 44)
        s.text(x + 8, y + 11, "REV  DESCRIPTION              DATE", anchor="lm")
        for j, rev in enumerate("AB"):
            s.text(x + 8, y + 33 + 22 * j, f"{rev}    {r.choice(('INITIAL RELEASE', 'HOLE SIZE CHANGED', 'ADDED FILLETS', 'NOTE 3 ADDED'))}"
                   f"   {r.randint(1, 28):02d}/{r.randint(1, 12):02d}/2{r.randint(3, 6)}", anchor="lm")


def _title(s, r, gen, hard):
    w, h = SIZE
    x, y = w - 430, h - 168
    s.d.rectangle((x, y, w - 24, h - 24), outline="black", width=2)
    rows = [f"TITLE: {r.choice(('MOUNTING PLATE', 'BRACKET PLATE', 'COVER PLATE', 'SPACER PLATE', 'BASE PLATE'))}",
            f"MATERIAL: {r.choice(('AL 6061-T6', 'S275 STEEL', 'SS 304', 'AL 5083'))}    FINISH: {r.choice(('ANODISE', 'ZINC PLATE', 'NONE', 'POWDER COAT'))}",
            "UNLESS OTHERWISE SPECIFIED:",
            f"X ±{fmt(gen[0])}    X.X ±{fmt(gen[1])}    X.XX ±{fmt(gen[2])}",
            f"DWG {r.randint(1000, 9999)}-{r.randint(1, 20):02d}   REV {r.choice('ABCD')}   SCALE 1:{r.choice((1, 2, 5))}   SHEET 1/1"]
    for j, t in enumerate(rows):
        s.text(x + 10, y + 16 + 28 * j, t, anchor="lm")
        if j:
            s.line(x, y + 2 + 28 * j, w - 24, y + 2 + 28 * j, fill=(120, 120, 120))
    notes = ["DEBURR ALL EDGES.", "BREAK SHARP EDGES 0.5 MAX.", "SURFACE FINISH RA 3.2.",
             "DO NOT SCALE DRAWING.", "MARK PART NO. WITH 3 mm CHARACTERS.", "REMOVE ALL BURRS AFTER ANODISE."]
    r.shuffle(notes)
    s.text(40, h - 160, "NOTES:", anchor="lm")
    for j, t in enumerate(notes[: 4 if hard else 2]):
        s.text(40, h - 136 + 22 * j, f"{j + 1}. {t}", anchor="lm")


def _scan(img, r):
    img = img.convert("L").rotate(r.uniform(-1.5, 1.5), resample=Image.BICUBIC, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 0.7)))
    # Image.effect_noise draws from an unseeded C generator. The seed comes from a copy of r, so that r itself moves on as before
    # and the JPEG quality below does not change.
    sigma, own = r.uniform(8, 16), random.Random()
    own.setstate(r.getstate())
    grain = np.random.default_rng(own.getrandbits(64)).normal(128, sigma, (img.size[1], img.size[0]))
    noise = Image.fromarray(np.clip(np.rint(grain), 0, 255).astype(np.uint8))
    img = Image.blend(img, noise, 0.08)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=r.randint(55, 80))
    img = Image.open(buf).convert("RGB")
    tint = Image.new("RGB", img.size, (246, 242, 232))
    return Image.composite(img, tint, img.convert("L").point(lambda v: 255 - v))
