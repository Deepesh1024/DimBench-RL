import argparse, collections, json
from common import MODEL, generate, load, maker
from scoring import answered, item_score, wilson

a = argparse.ArgumentParser()
a.add_argument("--model", default=MODEL); a.add_argument("--adapter"); a.add_argument("--name", required=True)
a.add_argument("--n", type=int, default=500); a.add_argument("--batch", type=int, default=32)
a.add_argument("--max-new", type=int, default=256); a.add_argument("--out", default="results.jsonl")
a.add_argument("--gen", default="v1", choices=["v1", "v2", "3d", "rfq"])
c = a.parse_args()
make = maker(c.gen)
m, p = load(c.model, c.adapter)
for split in ("test", "hard"):
    items = [make(split, i) for i in range(c.n)]
    texts = []
    for s in range(0, c.n, c.batch):
        texts += generate(m, p, items[s:s + c.batch], c.max_new)
    sc = [item_score(t, e) for t, e in zip(texts, items)]
    ok = [s >= 0.999 for s in sc]
    by = collections.defaultdict(list)
    for e, s in zip(items, sc):
        by[e["kind"]].append(s)
    row = dict(name=c.name, gen=c.gen, split=split, n=c.n, accuracy=round(sum(ok) / c.n, 3), ci95=wilson(sum(ok), c.n),
               mean_score=round(sum(sc) / c.n, 3), answered=round(sum(answered(t, e) for t, e in zip(texts, items)) / c.n, 3),
               by_kind={k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())})
    print(json.dumps(row), flush=True)
    open(c.out, "a").write(json.dumps(row) + "\n")
    with open(f"outputs_{c.name}_{split}.jsonl", "w") as f:
        for t, e, o, s in zip(texts, items, ok, sc):
            f.write(json.dumps(dict(kind=e["kind"], answer=e["answer"], scorer=e.get("scorer"), score=s, ok=o, text=t)) + "\n")
