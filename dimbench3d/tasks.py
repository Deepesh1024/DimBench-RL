"""DimBench-3D items: one image, one question, one exact numeric answer.

Kinds
  count     : how many holes does the part have (drawing)
  volume    : part volume in cm^3 to 0.1, which needs every view and every hole callout (drawing)
  derived   : one family-specific size that is never printed and must be worked out from two dimensions
  match     : which of four isometric views is the part on the drawing (the others differ visibly)
  mismatch  : drawing + a feature summary read from the part's STEP file; give the printed value that
              disagrees with the CAD model, or 0 if the drawing is consistent

Splits: train/test use the plate and bracket families; hard uses the stepped block with counterbores
(an unseen family and an unseen hole type) on tinted paper.
"""
import math
import os
import random
import tempfile

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from PIL import Image

from .parts import _signature, build, mutate, sample
from .views import dimensions, drawing, fmt, iso

KINDS = ("count", "volume", "derived", "match", "mismatch")
_SEED = {"train": 21_000_000, "test": 22_000_000, "hard": 23_000_000}
TAIL = " Think step by step, then give only the number inside <answer></answer>."
DRAW = "This is an engineering drawing of a machined part in third-angle projection (top, front and right views). All dimensions are in mm."


# ----------------------------------------------------------------------------------------------- STEP

def export_step(solid, path):
    cq.exporters.export(solid, path, exportType="STEP")


def _r(v):
    v = round(v, 3)
    return fmt(0.0 if v == 0 else v)


def step_summary(path):
    """Read a STEP file back and describe its faces the way a CAD API would: no part parameters used."""
    shape = cq.importers.importStep(path).val()
    bb = shape.BoundingBox()
    cyl, planes = {}, []
    for f in shape.Faces():
        ad = BRepAdaptor_Surface(f.wrapped)
        fb = f.BoundingBox()
        if ad.GetType() == GeomAbs_Cylinder:
            c = ad.Cylinder()
            ax, loc = c.Axis().Direction(), c.Axis().Location()
            comp = [abs(ax.X()), abs(ax.Y()), abs(ax.Z())]
            a = "XYZ"[comp.index(max(comp))]
            centre = {"X": (loc.Y(), loc.Z()), "Y": (loc.X(), loc.Z()), "Z": (loc.X(), loc.Y())}[a]
            lo, hi = {"X": (fb.xmin, fb.xmax), "Y": (fb.ymin, fb.ymax), "Z": (fb.zmin, fb.zmax)}[a]
            key = (a, round(centre[0], 3), round(centre[1], 3), round(2 * c.Radius(), 3))
            e = cyl.setdefault(key, [lo, hi])
            e[0], e[1] = min(e[0], lo), max(e[1], hi)
        elif ad.GetType() == GeomAbs_Plane:
            n = f.normalAt()
            comp = [abs(n.x), abs(n.y), abs(n.z)]
            a = "XYZ"[comp.index(max(comp))]
            sign = "+" if (n.x, n.y, n.z)["XYZ".index(a)] > 0 else "-"
            at = {"X": fb.xmin, "Y": fb.ymin, "Z": fb.zmin}[a]
            span = {"X": ("Y", fb.ymin, fb.ymax, "Z", fb.zmin, fb.zmax),
                    "Y": ("X", fb.xmin, fb.xmax, "Z", fb.zmin, fb.zmax),
                    "Z": ("X", fb.xmin, fb.xmax, "Y", fb.ymin, fb.ymax)}[a]
            planes.append((a, sign, at, span))

    lines = ["STEP model summary (mm). Datum: X0 Y0 Z0 at the front-left-bottom corner.",
             f"Bounding box: X {_r(bb.xmin)} to {_r(bb.xmax)}, Y {_r(bb.ymin)} to {_r(bb.ymax)}, "
             f"Z {_r(bb.zmin)} to {_r(bb.zmax)}",
             "Cylindrical faces (axis, centre, diameter, extent along the axis):"]
    other = {"X": "YZ", "Y": "XZ", "Z": "XY"}
    for (a, c0, c1, dia), (lo, hi) in sorted(cyl.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1], kv[0][3])):
        o = other[a]
        lines.append(f"- axis {a}, centre {o[0]} {_r(c0)} {o[1]} {_r(c1)}, diameter {_r(dia)}, "
                     f"{a} {_r(lo)} to {_r(hi)}")
    lines.append("Planar faces (normal, position, extent):")
    for a, sign, at, (p, p0, p1, q, q0, q1) in sorted(planes, key=lambda t: (t[0], t[2], t[1])):
        lines.append(f"- normal {sign}{a} at {a} {_r(at)}: {p} {_r(p0)} to {_r(p1)}, {q} {_r(q0)} to {_r(q1)}")
    return "\n".join(lines), len(cyl)


# ---------------------------------------------------------------------------------------------- items

def _family(split, r):
    return "stepped" if split == "hard" else r.choice(("plate", "bracket"))


def _derived(part, r):
    """(question, answer): a size that is not printed and needs two dimensions."""
    p = part.p
    if part.family == "plate":
        g = part.holes[0]
        if not g.through:
            return "How much material (in mm) is left below the bottom of each blind hole?", p["T"] - g.depth
        if p.get("pocket"):
            return "How thick (in mm) is the plate under the floor of the pocket?", p["T"] - p["pocket"][4]
        xs = sorted({a for a, _ in g.centres})
        if len(xs) > 1:
            return ("What is the distance in mm from the centre of the leftmost hole to the centre of the "
                    "rightmost hole?"), xs[-1] - xs[0]
        return "How far (in mm) is the hole centre from the right-hand edge of the plate?", part.L - xs[0]
    if part.family == "bracket":
        if r.random() < 0.5:
            return "What is the height in mm of the upright flange above the top face of the base?", part.H - p["t1"]
        zs = sorted({b for _, b in part.holes[1].centres})
        return ("How far in mm is the centre of the lowest flange hole above the top face of the base?",
                zs[0] - p["t1"])
    g = part.holes[0]
    if r.random() < 0.5:
        return ("How long in mm is the plain (non-counterbored) part of each counterbored hole?",
                part.H - p["sh"] - g.cbore_depth)
    return "What is the length in mm of the raised (un-stepped) portion of the block?", part.L - p["sl"]


def _alter(dims, key, r):
    v = dims[key]
    others = {x for k, x in dims.items() if k != key}
    for _ in range(40):
        delta = r.choice((1, 2, 3, 5, 0.5, 10)) * r.choice((-1, 1))
        w = v + delta
        if w > 0.5 and w not in others and w != v:
            return w
    return v + 7


def _composite(left, opts, size=(1500, 760)):
    img = Image.new("RGB", size, "white")
    lw = int(size[0] * 0.66)
    img.paste(left.resize((lw, int(lw * left.height / left.width))), (0, (size[1] - int(lw * left.height / left.width)) // 2))
    w, h = (size[0] - lw) // 2, size[1] // 2
    for k, o in enumerate(opts):
        img.paste(o.resize((w, h)), (lw + (k % 2) * w, (k // 2) * h))
    return img


def make(split, i, keep_step=None):
    """One item. `keep_step` = a directory to write the part's STEP file into (else a temp file)."""
    r = random.Random(_SEED[split] + i)
    hard = split == "hard"
    fam = _family(split, r)
    part = sample(fam, r)
    solid = build(part)
    kind = r.choice(KINDS)
    item = {"split": split, "id": i, "family": fam, "kind": kind, "tol": 0.0051,
            "n_holes": part.n_holes, "volume_mm3": round(part.volume(), 3)}

    if kind in ("count", "volume", "derived"):
        img = drawing(part, solid, hard=hard)
        if kind == "count":
            q, a = "How many holes does this part have in total? Count every hole, in every view.", part.n_holes
        elif kind == "volume":
            q, a = ("What is the volume of the part in cm³? Round to one decimal place.",
                    round(part.volume() / 1000, 1))
            item["tol"] = 0.051
        else:
            q, a = _derived(part, r)
        item.update(question=f"{DRAW} {q}{TAIL}", image=img, answer=float(a))

    elif kind == "match":
        opts, seen = [solid], {_signature(part)}
        tries = 0
        while len(opts) < 4 and tries < 60:
            tries += 1
            m = mutate(part, r)
            if m is None or _signature(m) in seen:
                continue
            try:
                opts.append(build(m))
                seen.add(_signature(m))
            except AssertionError:
                continue
        while len(opts) < 4:  # fall back to other parts of the same family
            o = sample(fam, r)
            if _signature(o) not in seen:
                opts.append(build(o))
                seen.add(_signature(o))
        order = list(range(4))
        r.shuffle(order)
        isos = [iso(opts[j], label=str(k + 1)) for k, j in enumerate(order)]
        img = _composite(drawing(part, solid, hard=hard), isos)
        a = order.index(0) + 1
        q = ("On the left is an engineering drawing of a part in third-angle projection (dimensions in mm). "
             "On the right are four isometric views numbered 1 to 4. Which view shows the same part as the drawing?")
        item.update(question=f"{q}{TAIL}", image=img, answer=float(a))

    else:  # mismatch
        dims = dimensions(part)
        wrong, a = None, 0.0
        if r.random() < 0.5:
            key = r.choice(sorted(dims))
            wrong = {key: _alter(dims, key, r)}
            a = float(wrong[key])
            item["altered"] = key
        img = drawing(part, solid, wrong=wrong, hard=hard)
        d = keep_step or tempfile.mkdtemp()
        path = os.path.join(d, f"{split}_{i:06d}.step")
        export_step(solid, path)
        summary, n_cyl = step_summary(path)
        if not keep_step:
            os.remove(path)
        item["step"] = path if keep_step else None
        q = (f"{DRAW} Below is a summary of the part's 3D CAD model, read from its STEP file.\n\n{summary}\n\n"
             "Does every dimension printed on the drawing agree with the CAD model? At most one does not. "
             "If one disagrees, give the value printed on the drawing for that dimension. If all agree, answer 0.")
        item.update(question=f"{q}{TAIL}", image=img, answer=a)
    return item
