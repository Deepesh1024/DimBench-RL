"""Preference pairs: a correct sample of the model is preferred over a wrong one.
Only prompts where the model produced both are kept, so no text is written by hand."""
import argparse, json
from common import MODEL, generate, load, maker
from scoring import correct

a = argparse.ArgumentParser()
a.add_argument("--model", default=MODEL); a.add_argument("--n", type=int, default=3000)
a.add_argument("--k", type=int, default=6); a.add_argument("--batch", type=int, default=16)
a.add_argument("--max-new", type=int, default=256); a.add_argument("--out", default="pairs.jsonl")
a.add_argument("--gen", default="v1", choices=["v1", "v2"])
c = a.parse_args()
make = maker(c.gen)
m, p = load(c.model)
kept = 0
with open(c.out, "w") as f:
    for s in range(0, c.n, c.batch):
        ids = list(range(s, min(s + c.batch, c.n)))
        items = [make("train", i) for i in ids]
        out = generate(m, p, items, c.max_new, sample=c.k)
        for j, (i, e) in enumerate(zip(ids, items)):
            g = out[j * c.k:(j + 1) * c.k]
            good = [t for t in g if correct(t, e["answer"])]
            bad = [t for t in g if not correct(t, e["answer"])]
            if good and bad:
                f.write(json.dumps(dict(i=i, gen=c.gen, chosen=good[0], rejected=bad[0])) + "\n"); kept += 1
print(f"kept {kept} of {c.n}")
