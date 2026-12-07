"""Load pre-generated DimBench-3D items from disk (no CadQuery needed on the GPU machine).

Items are written by make_3d.py into <DB3D_DIR>/<split>/ (default out3d/). make(split, i) returns the same
dict shape as drawings.make / drawings2.make: question, image (PIL), answer, kind, plus group and tol.
"""
import functools
import json
import os

from PIL import Image

ROOT = os.environ.get("DB3D_DIR", "out3d")


@functools.lru_cache(maxsize=None)
def _index(split):
    d = os.path.join(ROOT, split)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"{d} missing: run make_3d.py --split {split} first (or set DB3D_DIR)")
    rows = {}
    for f in sorted(os.listdir(d)):
        if f.startswith("items_") and f.endswith(".jsonl"):
            for line in open(os.path.join(d, f)):
                x = json.loads(line)
                rows[x["id"]] = x
    return rows


def count(split):
    return len(_index(split))


def make(split, i):
    rows = _index(split)
    if i not in rows:
        raise KeyError(f"DimBench-3D {split} item {i} not generated ({len(rows)} on disk in {ROOT}/{split})")
    x = dict(rows[i])
    x["image"] = Image.open(os.path.join(ROOT, split, x["image"])).convert("RGB")
    x["group"] = x["kind"]
    return x
