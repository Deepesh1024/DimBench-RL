"""The training data of version 2: the drawings version 1 did not get to, plus 2,400 new ones, shuffled, without any test part.

    python make_set.py --n 2400 --out train --seed 78000000 --train        # the data of version 1
    python make_set.py --n 2400 --out train_more --seed 78100000 --train
    python make_data_v2.py
"""
import json
import random
import shutil
from pathlib import Path

read = lambda d: [json.loads(x) for x in open(f"{d}/items.jsonl")]
key = lambda x: json.dumps(x["part"], sort_keys=True)
out = Path("data_v2")
seen = {key(x) for d in ("tests/set1", "tests/set2") for x in read(d)}
old = read("train")
old = [old[i] for i in random.Random(0).sample(range(len(old)), len(old))[187 * 8:]]  # version 1 used 187 steps of 8, in this order
rows = [("train", x) for x in old] + [("train_more", x) for x in read("train_more")]
n = len(rows)
rows = [(d, x) for d, x in rows if not (key(x) in seen or seen.add(key(x)))]
random.Random(1).shuffle(rows)
out.mkdir(exist_ok=True)
with open(out / "items.jsonl", "w") as f:
    for i, (d, x) in enumerate(rows):
        shutil.copy(f"{d}/{x['id']:04d}.webp", out / f"{i:04d}.webp")
        f.write(json.dumps({"id": i, "program": x["program"].split("\n", 1)[1]}) + "\n")  # the import line is added back in training
print(len(rows), "training sheets,", n - len(rows), "dropped as copies")
