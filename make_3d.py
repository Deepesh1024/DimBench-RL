"""Write a DimBench-3D split to disk: PNG per item, STEP files for mismatch items, one JSONL index.

    .venv-cad/bin/python make_3d.py --split test --n 500 --out out3d
"""
import argparse
import collections
import json
import os
import time

from dimbench3d.tasks import make


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "test", "hard"), required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="out3d")
    a = ap.parse_args()

    d = os.path.join(a.out, a.split)
    os.makedirs(os.path.join(d, "img"), exist_ok=True)
    os.makedirs(os.path.join(d, "step"), exist_ok=True)
    kinds, t0 = collections.Counter(), time.time()
    with open(os.path.join(d, f"items_{a.start}_{a.start + a.n}.jsonl"), "w") as f:
        for i in range(a.start, a.start + a.n):
            it = make(a.split, i, keep_step=os.path.join(d, "step"))
            img = os.path.join("img", f"{i:06d}.png")
            it.pop("image").save(os.path.join(d, img))
            it["image"] = img
            if it.get("step"):
                it["step"] = os.path.relpath(it["step"], d)
            f.write(json.dumps(it) + "\n")
            kinds[it["kind"]] += 1
    print(f"{a.split}: {a.n} items in {time.time() - t0:.1f}s -> {d}  {dict(kinds)}")


if __name__ == "__main__":
    main()
