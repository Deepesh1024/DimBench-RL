"""DimBench-RFQ items for stage 1 (read) and stage 2 (extract). Every answer is JSON and gets partial credit.

Kinds
  read_title        title block and notes: drawing number, material, finish, tolerances, scale, mass, projection
  read_dims         every value printed on a dimension line, exactly as printed (multiset F1)
  read_callouts     every line of every leader callout: holes, threads, grooves, chamfers (multiset F1)
  extract_holes     the hole table: kind, count, size, thread, depth, counterbore, countersink, fit, bolt circle
  extract_envelope  prismatic or turned, and the stock envelope
  extract_profile   turned profile of a shaft: diameters, lengths and fits left to right, thread, groove, cross hole

Splits: train/test use milled blocks and turned shafts on an English title block, first- or third-angle;
hard adds turned flanges (an unseen family) and draws everything on a bilingual DIN-style sheet that shows the
projection only as a symbol, printed and scanned (skew, blur, JPEG).
"""
import json
import random

from .parts import build, envelope, hole_table, profile, sample
from .sheet import drawing

_SEED = {"train": 31_000_000, "test": 32_000_000, "hard": 33_000_000}
TAIL = " Give only the JSON inside <answer></answer>."
STAGE = {"read_title": 1, "read_dims": 1, "read_callouts": 1,
         "extract_holes": 2, "extract_envelope": 2, "extract_profile": 2}

ALU = [("EN AW-6082 T6", 2.70), ("EN AW-7075 T6", 2.81), ("EN AW-5083 H111", 2.66)]
STEEL = [("S235JR", 7.85), ("C45E", 7.85), ("42CrMo4+QT", 7.85), ("16MnCr5", 7.85), ("11SMnPb30", 7.85)]
STAINLESS = [("1.4305", 7.90), ("1.4404", 8.00)]
PLASTIC = [("POM-C", 1.41), ("PA6", 1.14)]
FINISH = {"alu": ["ANODIZE CLEAR 10 µm", "ANODIZE BLACK 15 µm", "HARD ANODIZE 25 µm", "NONE"],
          "steel": ["ZINC PLATED Fe/Zn 8", "BLACK OXIDE", "NICKEL PLATED 10 µm", "NONE"],
          "stainless": ["PASSIVATED", "ELECTROPOLISHED", "NONE"], "plastic": ["NONE"]}
TITLES = {"block": ["MOUNTING PLATE", "ADAPTER BLOCK", "CLAMP BASE", "GUIDE BLOCK", "SENSOR PLATE", "SPACER BLOCK"],
          "shaft": ["DRIVE SHAFT", "IDLER PIN", "SPINDLE", "GUIDE PIN", "ADAPTER SHAFT", "STUB AXLE"],
          "flange": ["BEARING FLANGE", "COUPLING FLANGE", "COVER FLANGE", "PUMP FLANGE"]}

Q = {
    "read_title": ('Read the title block and the notes of this drawing. JSON: {"title": str, "drawing_no": str, '
                   '"revision": str, "material": str, "finish": str, "general_tolerance": str, "scale": str, '
                   '"mass": str, "roughness": str, "projection": "first" or "third"}.'),
    "read_dims": ("List every value printed on a dimension line of this drawing, exactly as printed, including Ø, "
                  "tolerances and fits. Leave out hole and thread callouts, notes and the title block. A value "
                  "printed twice is listed twice. JSON: a list of strings."),
    "read_callouts": ("List every line of text attached to a leader arrow on this drawing (hole, thread, groove and "
                      "chamfer callouts), exactly as printed, one string per line. JSON: a list of strings."),
    "extract_holes": ('List every group of identical holes on this part. JSON: a list of {"kind": "plain", "tapped", '
                      '"cbore" or "csink", "count": int, "dia": drilled or clearance diameter in mm (null for tapped '
                      'holes), "thread": e.g. "M8x1.25" or null, "depth": "THRU" or the depth in mm (thread depth for '
                      'tapped holes), "cbore_dia": mm or null, "cbore_depth": mm or null, "csk_dia": mm or null, '
                      '"fit": e.g. "H7" or null, "pcd": bolt circle diameter in mm or null}.'),
    "extract_envelope": ('Is this a prismatic (milled) or a turned part, and what stock envelope does it need? JSON: '
                         '{"type": "prismatic", "length": mm, "width": mm, "height": mm} or '
                         '{"type": "turned", "length": mm, "max_dia": mm}.'),
    "extract_profile": ('Describe the turned profile of this shaft. JSON: {"segments": [{"dia": mm, "length": mm, '
                        '"tol": fit or tolerance as printed, or null}] from left to right as drawn, "thread": '
                        '{"size": e.g. "M16x1.5", "length": mm, "end": "left" or "right"} or null, "groove": '
                        '{"width": mm, "dia": mm, "x": mm from the left end to the groove} or null, "cross_hole": '
                        '{"dia": mm, "x": mm from the left end to the hole centre} or null}.'),
}
DRAW = "This is a manufacturing drawing from a request for quotation."


def _title(part, solid, r):
    fam = part.family
    if fam == "shaft":
        group = r.choices(["steel", "stainless", "alu"], [6, 2, 1])[0]
    elif fam == "flange":
        group = r.choices(["steel", "stainless", "alu"], [4, 2, 2])[0]
    else:
        group = r.choices(["alu", "steel", "stainless", "plastic"], [5, 3, 1, 1])[0]
    pool = {"alu": ALU, "steel": STEEL, "stainless": STAINLESS, "plastic": PLASTIC}[group]
    if fam == "shaft" and group == "steel":
        pool = [m for m in STEEL if m[0] != "S235JR"]
    mat, rho = r.choice(pool)
    finish = "PER CUSTOMER SPECIFICATION" if r.random() < 0.1 else r.choice(FINISH[group])
    kg = solid.val().Volume() * rho / 1e6
    return {"title": r.choice(TITLES[fam]),
            "drawing_no": f"{r.choice(['DB', 'RFQ', 'MC', 'PRT'])}-{r.randint(1000, 9999)}-{r.randint(1, 99):02d}",
            "revision": r.choice("ABCDE"), "material": mat, "finish": finish,
            "general_tolerance": r.choice(["ISO 2768-mK", "ISO 2768-fH", "ISO 2768-mH", "ISO 2768-m", "ISO 2768-f"]),
            "mass": f"{kg:.2f} kg" if kg >= 0.1 else f"{kg:.3f} kg",
            "roughness": r.choice(["Ra 3.2", "Ra 1.6", "Ra 6.3", "Ra 0.8"])}


def make(split, i):
    """One item. The task kind is drawn first and the part is resampled until it has what the kind asks about,
    so all six kinds are equally common."""
    r = random.Random(_SEED[split] + i)
    hard = split == "hard"
    kind = r.choice(sorted(STAGE))
    for _ in range(50):
        if kind == "extract_profile":
            fam = "shaft"
        elif hard:
            fam = r.choice(("flange", "flange", "block", "shaft"))
        else:
            fam = r.choice(("block", "block", "shaft"))
        part = sample(fam, r)
        holes = hole_table(part)
        if kind == "extract_holes" and not holes:
            continue
        solid = build(part)
        projection = r.choice(("first", "third"))
        title = _title(part, solid, r)
        img, dims, callouts, title = drawing(part, solid, title, projection, style="din" if hard else "std", r=r,
                                             show_projection_text=r.random() < 0.5,
                                             noise=random.Random(r.random()) if hard else None)
        if kind == "read_callouts" and not callouts:
            continue
        break
    if kind == "read_title":
        ans, scorer = dict(title, projection=projection), "fields"
    elif kind == "read_dims":
        ans, scorer = dims, "multiset"
    elif kind == "read_callouts":
        ans, scorer = callouts, "multiset"
    elif kind == "extract_holes":
        ans, scorer = holes, "records"
    elif kind == "extract_envelope":
        ans, scorer = envelope(part), "fields"
    else:
        ans, scorer = profile(part), "fields"
    return {"split": split, "id": i, "family": fam, "kind": kind, "stage": STAGE[kind], "scorer": scorer,
            "projection": projection, "style": "din" if hard else "std",
            "question": f"{DRAW} {Q[kind]}{TAIL}", "image": img, "answer": json.dumps(ans, ensure_ascii=False)}
