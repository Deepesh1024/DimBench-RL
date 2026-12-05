"""Synthetic dimensioned drawings with questions whose answers are known exactly.

Not real engineering drawings: simple plates with holes, linear dimensions,
symmetric tolerances and a title block. splits: train / test (same style, unseen
parts) / hard (unseen style: smaller text, more clutter, limit-style tolerances).
"""
import random

from PIL import Image, ImageDraw, ImageFont

PROMPT = ("This is a dimensioned drawing of a plate. All dimensions are in mm. {q} "
          "Think step by step, then give only the number inside <answer></answer>.")
KINDS = ("width", "hole_max", "hole_min", "count", "pitch", "edge", "thickness_max")
_SEED = {"train": 1_000_000, "test": 2_000_000, "hard": 3_000_000}


def _arrow(d, x1, y1, x2, y2):
    d.line((x1, y1, x2, y2), fill="black", width=1)
    for x, y, s in ((x1, y1, 1), (x2, y2, -1)):
        if y1 == y2:
            d.polygon([(x, y), (x + 6 * s, y - 3), (x + 6 * s, y + 3)], fill="black")
        else:
            d.polygon([(x, y), (x - 3, y + 6 * s), (x + 3, y + 6 * s)], fill="black")


def make(split, i):
    r = random.Random(_SEED[split] + i)
    hard = split == "hard"
    while True:                           # holes must not touch and must fit the plate
        W, H = r.randint(80, 240), r.randint(50, 140)
        n = r.choice((2, 3, 4) if not hard else (3, 4, 5, 6))
        dia, edge = r.randint(8, 40) / 2, r.randint(10, 16)
        edge += dia / 2
        pitch = int(2 * (W - 2 * edge) / (n - 1)) / 2
        W = 2 * edge + pitch * (n - 1)    # exact, so every route to an answer agrees
        if pitch >= dia + 4 and H >= dia + 16:
            break
    tol = r.choice((0.05, 0.1, 0.15, 0.2, 0.25))
    thick, ttol = r.randint(6, 30) / 2, r.choice((0.1, 0.2, 0.3))
    kind = r.choice(KINDS)
    q, a = {
        "width": ("What is the overall width of the plate?", W),
        "hole_max": ("What is the maximum permitted hole diameter?", dia + tol),
        "hole_min": ("What is the minimum permitted hole diameter?", dia - tol),
        "count": ("How many holes does the plate have?", n),
        "pitch": ("What is the centre distance between the first and last hole?", pitch * (n - 1)),
        "edge": ("What is the distance from the left edge to the nearest point on the first hole?",
                 edge - dia / 2),
        "thickness_max": ("What is the maximum permitted plate thickness?", thick + ttol),
    }[kind]
    img = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(img)
    f = ImageFont.load_default(size=14 if hard else 18)
    k = min(440 / W, 190 / H)
    x0, y0 = 100, 70
    x1, y1 = x0 + W * k, y0 + H * k
    cy = (y0 + y1) / 2
    d.rectangle((x0, y0, x1, y1), outline="black", width=2)
    cx = [x0 + (edge + j * pitch) * k for j in range(n)]
    for c in cx:
        rr = dia / 2 * k
        d.ellipse((c - rr, cy - rr, c + rr, cy + rr), outline="black", width=2)
        d.line((c - rr - 5, cy, c + rr + 5, cy), fill="gray")
        d.line((c, cy - rr - 5, c, cy + rr + 5), fill="gray")
    txt = lambda x, y, s: d.text((x, y), s, fill="black", font=f, anchor="mm")
    _arrow(d, x0, y1 + 88, x1, y1 + 88)
    txt((x0 + x1) / 2, y1 + 101, f"{W:g}")
    _arrow(d, x0 - 40, y0, x0 - 40, y1)
    txt(x0 - 66, cy, f"{H}")
    _arrow(d, x0, y1 + 18, cx[0], y1 + 18)
    txt((x0 + cx[0]) / 2, y1 + 31, f"{edge:g}")
    _arrow(d, cx[0], y1 + 52, cx[1], y1 + 52)
    txt((cx[0] + cx[1]) / 2, y1 + 65, f"{pitch:g} TYP")
    t = (f"{n}X DIA {dia + tol:g} / {dia - tol:g}" if hard else f"{n}X DIA {dia:g} ±{tol:g}")
    if kind == "count":
        t = t.split(" ", 1)[1]            # the holes must be counted, not read
    d.line((cx[-1], cy - dia / 2 * k, cx[-1] + 18, y0 - 18), fill="black")
    txt(min(cx[-1] + 10, 540), y0 - 30, t)
    d.rectangle((330, 400, 630, 470), outline="black")
    txt(480, 420, f"PLATE THK {thick:g} ±{ttol:g}")
    txt(480, 450, f"DWG {r.randint(1000, 9999)}  REV {r.choice('ABCD')}  SCALE 1:{r.choice((1, 2, 5))}")
    if hard:
        for j in range(3):
            txt(120 + 10 * j, 420 + 18 * j, r.choice(("DEBURR EDGES", "RA 3.2", "MATL AL6061", "ANODISE", "ISO 2768-M")))
    return dict(image=img, question=PROMPT.format(q=q), answer=round(float(a), 3), kind=kind)
