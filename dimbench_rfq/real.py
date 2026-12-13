"""Real machining drawings with hand-checked answer keys, asked with the same questions as DimBench-RFQ.

Layout: real/<set>/labels.json (answer keys) and real/<set>/png/<sheet>.png (rendered sheets, not in git).
make(set, i) returns an item like dimbench_rfq.disk.make, plus "sheet" and "ignore". Sheets are resized so the long
side is 1400 px, the width of the synthetic training sheets. Set REAL_DIR to move the root (default real/).

Names take optional suffixes, in this order: "<set>[@train|@test][+ocr][+tiles]".
  @train / @test   only the sheets labels.json["splits"]["train"] lists (by sheet-name prefix), or all the others.
  +ocr             the sheet's OCR text added to the question (real/<set>/ocr/<sheet>.json, made by ocr_sheets.py):
                   each box as its text and centre on a 0-1000 grid, top to bottom.
  +tiles           five images instead of one: the sheet at 1400 px, then its four quarters cut from the full-size
                   render (2000 px wide for NIST) with 8% overlap, so small symbols reach the model at full resolution.
  +ocr+tiles       both: the OCR text in the question and the five images.
"""
import functools
import json
import os

from PIL import Image

from .questions import DRAW, Q, TAIL

ROOT = os.environ.get("REAL_DIR", "real")
SCORER = {"read_title": "fields", "read_dims": "multiset", "read_callouts": "multiset",
          "extract_holes": "records", "extract_envelope": "envelope", "extract_profile": "fields",
          "read_gdt": "gdt"}
STAGE = {"read_title": 1, "read_dims": 1, "read_callouts": 1, "extract_holes": 2, "extract_envelope": 2,
         "extract_profile": 2, "read_gdt": 1}


@functools.lru_cache(maxsize=None)
def _items(name):
    lab = json.load(open(os.path.join(ROOT, name, "labels.json")))
    out = []
    question_notes = lab.get("question_notes", {})
    for sheet, kinds in lab["sheets"].items():
        for kind, v in kinds.items():
            out.append({"sheet": sheet, "kind": kind, "answer": v["answer"],
                        "ignore": v.get("ignore", []), "question_note": question_notes.get(kind)})
    return out


def _split(name):
    """"nist@test+ocr+tiles" -> ("nist", "test", {"ocr", "tiles"})."""
    mode = set()
    for m in ("tiles", "ocr"):  # stripped from the end, so the order in the name is +ocr then +tiles
        if name.endswith("+" + m):
            name = name[:-len(m) - 1]
            mode.add(m)
    assert "+" not in name, f"unknown suffix in {name!r}: use [+ocr][+tiles] in that order"
    part = None
    if "@" in name:
        name, part = name.split("@")
        assert part in ("train", "test"), part
    return name, part, mode


@functools.lru_cache(maxsize=None)
def _subset(name, part):
    items = _items(name)
    if part is None:
        return items
    train = tuple(json.load(open(os.path.join(ROOT, name, "labels.json")))["splits"]["train"])
    return [x for x in items if x["sheet"].startswith(train) == (part == "train")]


def tiles(img, overlap=0.08):
    """The four quarters of a sheet, each widened by `overlap` of the sheet size into its neighbours."""
    w, h = img.size
    ow, oh = round(w * overlap / 2), round(h * overlap / 2)
    out = []
    for y0, y1 in ((0, h // 2 + oh), (h // 2 - oh, h)):
        for x0, x1 in ((0, w // 2 + ow), (w // 2 - ow, w)):
            out.append(img.crop((x0, y0, x1, y1)))
    return out


TILES_NOTE = (" The first image is the whole sheet; the next four are its top-left, top-right, bottom-left and "
              "bottom-right quarters at full resolution, overlapping slightly. A frame near a cut can appear in two "
              "quarters: list each frame once.")


def ocr_text(name, sheet):
    boxes = json.load(open(os.path.join(ROOT, name, "ocr", sheet + ".json")))
    boxes.sort(key=lambda b: (b["box"][1] + b["box"][3], b["box"][0]))
    lines = "; ".join(f'{b["text"]} @({(b["box"][0] + b["box"][2]) // 2},{(b["box"][1] + b["box"][3]) // 2})'
                      for b in boxes)
    return (" OCR found this text on the sheet, each with its centre on a 0-1000 grid. It often misreads symbols "
            f"and can miss or merge text, so check it against the image: {lines}.")


def count(name):
    name, part, _ = _split(name)
    return len(_subset(name, part))


def make(name, i):
    full = name
    name, part, mode = _split(name)
    x = _subset(name, part)[i]
    big = Image.open(os.path.join(ROOT, name, "png", x["sheet"] + ".png")).convert("RGB")
    img, k = big, 1400 / max(big.size)
    if k < 1:
        img = big.resize((round(big.width * k), round(big.height * k)), Image.LANCZOS)
    note = f" {x['question_note']}" if x.get("question_note") else ""
    if "ocr" in mode:
        note += ocr_text(name, x["sheet"])
    if "tiles" in mode:
        note += TILES_NOTE
    e = {"split": full, "id": i, "sheet": x["sheet"], "kind": x["kind"], "group": x["kind"],
         "stage": STAGE[x["kind"]], "scorer": SCORER[x["kind"]], "ignore": x["ignore"],
         "question": f"{DRAW} {Q[x['kind']]}{note}{TAIL}", "image": img,
         "answer": json.dumps(x["answer"], ensure_ascii=False)}
    if "tiles" in mode:
        e["images"] = [img] + tiles(big)
    return e
