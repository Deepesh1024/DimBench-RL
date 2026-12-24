"""Drawings for the drawing-to-CAD test. Each sheet prints every size needed to rebuild the part.

Run on the Mac that has the sheet fonts:  python make_set.py --n 60 --out tests/set1
Writes NNN.png, NNN.step (the true solid) and items.jsonl. The seed is not used by any training or test split.
For training: --n 2400 --out train --seed 78000000 --train writes NNNN.webp and items.jsonl with the target program.
"""
import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cadquery as cq
import matplotlib.pyplot as plt
from dimbench_rfq import v3
from programs import program

if "--fixed" in sys.argv:  # the sheets of version 3; without it the first-angle top view is mirrored, as in the sets of versions 1 and 2
    v3.MIRRORED_FIRST = False

SEED = 77_000_000


def one(job):
    i, out, seed, train = job
    r = random.Random(seed + i)
    fam = "shaft" if i % 3 == 2 else "block"
    for _ in range(120):
        c = v3.Conv(r, "extract_holes")
        # print everything: hole depths, tap drills, metric threads with pitch, the overall length
        c.no_depth, c.tapdrill, c.inch, c.pitch, c.drop_overall = False, True, False, True, False
        part = v3.sample(fam, r)
        solid, proj = v3.solid_of(part, c), r.choice(("first", "third"))
        res = (v3.draw_block if fam == "block" else v3.draw_shaft)(part, solid, proj, c)
        if res is None:
            plt.close("all")
            continue
        sh, s, _, box = res
        v3.title_block(sh, v3.title_fields(part, solid, v3.S._scale_label(s), c), proj, c)
        if sh.clash():
            plt.close("all")
            continue
        if c.iso:
            sh.isometric(solid, box)
        break
    else:
        raise RuntimeError(f"{i}: no readable sheet")
    img = v3.scan(sh.image(), r)
    plt.close("all")
    if train:
        img.save(out / f"{i:04d}.webp", quality=85)
    else:
        img.save(out / f"{i:03d}.png")
        cq.exporters.export(solid, str(out / f"{i:03d}.step"))
    shape, p = solid.val(), part.p
    bb = shape.BoundingBox()
    feats = sum(len(g.centres) for g in part.holes) + sum(bool(p.get(k)) for k in ("pocket", "chamfer", "groove", "cross"))
    x = {"id": i, "family": fam, "projection": proj, "round": bool(c.round and fam == "block"), "features": feats,
            "volume": shape.Volume(), "bbox": [bb.xlen, bb.ylen, bb.zlen],
            "part": {"p": p, "holes": [vars(g) for g in part.holes]}}
    return dict(x, program=program(x)) if train else x


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=60)
    a.add_argument("--out", default="tests/set1")
    a.add_argument("--fixed", action="store_true", help="draw the top view of first-angle sheets as the standard says")
    a.add_argument("--seed", type=int, default=SEED)
    a.add_argument("--train", action="store_true")
    a.add_argument("--jobs", type=int, default=5)
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(a.jobs) as pool:
        rows = pool.map(one, [(i, out, a.seed, a.train) for i in range(a.n)], chunksize=1)
    (out / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    print(len(rows), "sheets")
