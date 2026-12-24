"""Puts the finished sheets together as the training data of version 3: data4/items.jsonl and one picture per sheet.

Sheets whose part or program also occurs in a test set are left out, and so are repeated programs.
"""
import json
import random
import shutil
from pathlib import Path

H = Path(__file__).resolve().parent
O = H / "data4"
rd = lambda p: [json.loads(x) for x in open(p)]
O.mkdir(exist_ok=True)
test = {x["program"] for d in ("test4", "test4hub", "real1") for x in rd(H / "tests" / d / "items.jsonl")}
parts = {json.dumps(x["part"], sort_keys=True) for d in ("set1", "set2") for x in rd(H.parent / "tests" / d / "items.jsonl")}
rows = [(H / f"train4/{x['id']:05d}.webp", x["program"], x["family"]) for x in rd(H / "train4/items.jsonl")]
assert "ubracket" not in {f for *_, f in rows}, "the held-out type is in the training set"
rows += [(H / f"train4hub/{x['id']:05d}.webp", x["program"], x["family"]) for x in rd(H / "train4hub/items.jsonl")]
rows += [(H / f"train4_old/{x['id']:04d}.webp", x["program"], x["family"]) for x in rd(H / "train4_old/items.jsonl") if json.dumps(x["part"], sort_keys=True) not in parts]
seen, keep = set(test), []
for r in rows:
    if r[1] not in seen:
        seen.add(r[1])
        keep.append(r)
random.Random(5).shuffle(keep)
with open(O / "items.jsonl", "w") as f:
    for i, (p, code, _) in enumerate(keep):
        shutil.copy(p, O / f"{i:05d}.webp")
        f.write(json.dumps({"id": i, "image": f"{i:05d}.webp", "program": code}) + "\n")
print(len(keep), "training sheets,", len(rows) - len(keep), "left out as copies")
