"""Write a DimBench-3D or DimBench-RFQ split to disk: PNG per item (STEP files for 3D mismatch items), JSONL index.

    .venv-cad/bin/python make_3d.py --split test --n 500 --out out3d --workers 8
    .venv-cad/bin/python make_3d.py --gen rfq --split test --n 500 --out outrfq --workers 8

Each worker writes its own items_<start>_<end>.jsonl; dimbench3d/disk.py reads them all.
"""
import argparse
import collections
import json
import os
import time
from multiprocessing import Pool


def chunk(args):
    split, start, n, out, gen = args
    if gen == "rfq":  # imported per worker: CadQuery is not fork-safe to share
        from dimbench_rfq.tasks import make as mk
        make = lambda s, i, keep_step=None: mk(s, i)  # noqa: E731
    else:
        from dimbench3d.tasks import make

    d = os.path.join(out, split)
    kinds = collections.Counter()
    with open(os.path.join(d, f"items_{start}_{start + n}.jsonl"), "w") as f:
        for i in range(start, start + n):
            it = make(split, i, keep_step=os.path.join(d, "step"))
            img = os.path.join("img", f"{i:06d}.png")
            it.pop("image").save(os.path.join(d, img))
            it["image"] = img
            if it.get("step"):
                it["step"] = os.path.relpath(it["step"], d)
            f.write(json.dumps(it) + "\n")
            kinds[it["kind"]] += 1
    return kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "test", "hard"), required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--gen", choices=("3d", "rfq"), default="3d")
    ap.add_argument("--out", default=None, help="default out3d/ or outrfq/")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    a.out = a.out or ("outrfq" if a.gen == "rfq" else "out3d")

    d = os.path.join(a.out, a.split)
    os.makedirs(os.path.join(d, "img"), exist_ok=True)
    os.makedirs(os.path.join(d, "step"), exist_ok=True)
    w = max(1, min(a.workers, a.n))
    size = -(-a.n // w)
    jobs = [(a.split, s, min(size, a.start + a.n - s), a.out, a.gen) for s in range(a.start, a.start + a.n, size)]
    t0 = time.time()
    if w == 1:
        results = [chunk(j) for j in jobs]
    else:
        with Pool(w) as pool:
            results = pool.map(chunk, jobs)
    kinds = sum(results, collections.Counter())
    print(f"{a.split}: {a.n} items in {time.time() - t0:.1f}s with {w} workers -> {d}  {dict(kinds)}")


if __name__ == "__main__":
    main()
