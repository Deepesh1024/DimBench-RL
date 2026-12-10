"""Real machining drawings with hand-checked answer keys, asked with the same questions as DimBench-RFQ.

Layout: real/<set>/labels.json (answer keys) and real/<set>/png/<sheet>.png (rendered sheets, not in git).
make(set, i) returns an item like dimbench_rfq.disk.make, plus "sheet" and "ignore". Sheets are resized so the long
side is 1400 px, the width of the synthetic training sheets. Set REAL_DIR to move the root (default real/).
"""
import functools
import json
import os

from PIL import Image

from .questions import DRAW, Q, TAIL

ROOT = os.environ.get("REAL_DIR", "real")
SCORER = {"read_title": "fields", "read_dims": "multiset", "read_callouts": "multiset",
          "extract_holes": "records", "extract_envelope": "envelope", "extract_profile": "fields"}
STAGE = {"read_title": 1, "read_dims": 1, "read_callouts": 1, "extract_holes": 2, "extract_envelope": 2,
         "extract_profile": 2}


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


def count(name):
    return len(_items(name))


def make(name, i):
    x = _items(name)[i]
    img = Image.open(os.path.join(ROOT, name, "png", x["sheet"] + ".png")).convert("RGB")
    k = 1400 / max(img.size)
    if k < 1:
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    note = f" {x['question_note']}" if x.get("question_note") else ""
    return {"split": name, "id": i, "sheet": x["sheet"], "kind": x["kind"], "group": x["kind"],
            "stage": STAGE[x["kind"]], "scorer": SCORER[x["kind"]], "ignore": x["ignore"],
            "question": f"{DRAW} {Q[x['kind']]}{note}{TAIL}", "image": img,
            "answer": json.dumps(x["answer"], ensure_ascii=False)}
