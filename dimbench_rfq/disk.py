"""Load pre-generated DimBench-RFQ items from disk (no CadQuery needed on the GPU machine).

Items are written by `make_3d.py --gen rfq` into <DBRFQ_DIR>/<split>/ (default outrfq/). make(split, i) returns
question, image (PIL), answer (a JSON string), scorer, kind, stage and group.
"""
import functools
import json
import os

from PIL import Image

ROOT = os.environ.get("DBRFQ_DIR", "outrfq")


@functools.lru_cache(maxsize=None)
def _index(split):
    d = os.path.join(ROOT, split)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"{d} missing: run make_3d.py --gen rfq --split {split} first (or set DBRFQ_DIR)")
    rows = {}
    for f in sorted(os.listdir(d)):
        if f.startswith("items_") and f.endswith(".jsonl"):
            for line in open(os.path.join(d, f)):
                x = json.loads(line)
                rows[x["id"]] = x
    return rows


def count(split):
    return len(_index(split))


def make(split, i, lazy=False):
    """lazy=True: "image" is the file's path instead of the decoded image (4,000 v3 sheets decode to 16.6 GB)."""
    rows = _index(split)
    if i not in rows:
        raise KeyError(f"DimBench-RFQ {split} item {i} not generated ({len(rows)} on disk in {ROOT}/{split})")
    x = dict(rows[i])
    x["image"] = os.path.join(ROOT, split, x["image"])
    with Image.open(x["image"]) as im:
        if not lazy or im.mode != "RGB":
            x["image"] = im.convert("RGB")
    x["group"] = x["kind"]
    return x
