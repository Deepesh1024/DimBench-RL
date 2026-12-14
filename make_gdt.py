"""Write generated GD&T sheets (dimbench_rfq/gdt.py) as a real-style set, so OCR, tiles and the question work exactly as
for the NIST sheets:

    .venv-cad/bin/python make_gdt.py --train 3000 --test 200 --workers 8     # -> real/gdtgen/png/*.png, labels.json
    python ocr_sheets.py gdtgen                                              # same pinned RapidOCR as real/nist

Train with --gen real:gdtgen@train+ocr+tiles; check with eval_vllm.py --gen real --splits gdtgen@test+ocr+tiles.
Sheets are named train_000123 / test_000045 and rebuilt exactly from their seeds, so none of this goes into git.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

ROOT = os.environ.get("REAL_DIR", "real")


def one(job):
    from dimbench_rfq.gdt import make_sheet  # imported per worker: CadQuery is not fork-safe to share
    split, i, d = job
    name = f"{split}_{i:06d}"
    img, records, fam = make_sheet(split, i)
    img.save(os.path.join(d, "png", name + ".png"), optimize=True)
    return name, records, fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--name", default="gdtgen")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = os.path.join(ROOT, a.name)
    os.makedirs(os.path.join(d, "png"), exist_ok=True)
    jobs = [("train", i, d) for i in range(a.train)] + [("test", i, d) for i in range(a.test)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs, chunksize=8)
    sheets = {name: {"read_gdt": {"answer": rec}} for name, rec, _ in res}
    lab = {"_about": "Generated GD&T sheets (dimbench_rfq/gdt.py): DimBench-RFQ parts with feature control frames drawn "
                     "on top. One record per frame line, exactly as drawn. Rebuilt from seeds by make_gdt.py.",
           "splits": {"train": ["train_"], "_about": "train_* for training, test_* to check the generator's own "
                                                     "held-out sheets; neither is NIST."},
           "sheets": sheets}
    json.dump(lab, open(os.path.join(d, "labels.json"), "w"), indent=0)
    n = sum(len(v["read_gdt"]["answer"]) for v in sheets.values())
    print(f"{len(sheets)} sheets, {n} frame lines in {time.time() - t0:.0f}s -> {d}")


if __name__ == "__main__":
    main()
