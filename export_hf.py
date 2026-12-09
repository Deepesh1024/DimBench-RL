"""Export generated DimBench-RFQ items to a Hugging Face dataset, check every answer key, and optionally push it.

  python export_hf.py --src outrfq2 --config rfq2 --out hf_export            # write parquet locally and check
  python export_hf.py --src outrfq2 --config rfq2 --push deep1024/dimbench-rfq  # also upload (needs `hf auth login`)

Each row is one drawing and one question, exactly as the models were evaluated: image, question, answer (a JSON
string), and the task metadata. Before writing anything, every answer key is scored against itself with
scoring.item_score and must get 1.0, so a broken key cannot be published.
"""
import argparse
import json
import os
import sys

from datasets import Dataset, DatasetDict, Features, Image, Value

from scoring import item_score

FEATURES = Features({
    "id": Value("int32"), "image": Image(), "question": Value("string"), "answer": Value("string"),
    "kind": Value("string"), "stage": Value("int8"), "scorer": Value("string"), "family": Value("string"),
    "projection": Value("string"), "style": Value("string"),
})


def rows(src, split):
    d = os.path.join(src, split)
    items = {}
    for f in sorted(os.listdir(d)):
        if f.startswith("items_") and f.endswith(".jsonl"):
            for line in open(os.path.join(d, f)):
                x = json.loads(line)
                items[x["id"]] = x
    out = []
    for i in sorted(items):
        x = items[i]
        if item_score(f"<answer>{x['answer']}</answer>", x) < 0.999:
            sys.exit(f"{split} item {i}: the answer key does not score 1.0 against itself")
        img = {"bytes": open(os.path.join(d, x["image"]), "rb").read(), "path": f"{split}_{i:06d}.png"}
        out.append({"id": i, "image": img, "question": x["question"], "answer": x["answer"],
                    "kind": x["kind"], "stage": x["stage"], "scorer": x["scorer"], "family": x["family"],
                    "projection": x["projection"], "style": x["style"]})
    return out


a = argparse.ArgumentParser()
a.add_argument("--src", required=True, help="generated items, e.g. outrfq2 (with train/ test/ hard/ inside)")
a.add_argument("--config", required=True, help="dataset config name, e.g. rfq2")
a.add_argument("--splits", nargs="+", default=["train", "test", "hard"])
a.add_argument("--out", default="hf_export", help="local folder for the parquet files")
a.add_argument("--push", help="Hugging Face dataset repo id to upload to")
c = a.parse_args()

dd = DatasetDict()
for s in c.splits:
    r = rows(c.src, s)
    dd[s] = Dataset.from_list(r, features=FEATURES)
    kinds = {}
    for x in r:
        kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    print(f"{c.config}/{s}: {len(r)} items, all keys score 1.0; {dict(sorted(kinds.items()))}")

for s, ds in dd.items():
    p = os.path.join(c.out, c.config, f"{s}.parquet")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    ds.to_parquet(p)
    print("wrote", p, f"{os.path.getsize(p) / 1e6:.1f} MB")

if c.push:
    dd.push_to_hub(c.push, config_name=c.config, private=False)
    print("pushed", c.config, "to", c.push)
