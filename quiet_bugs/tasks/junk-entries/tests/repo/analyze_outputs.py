"""Post-hoc analysis of outputs_<name>_<split>.jsonl (no GPU, no model).

Separates "learned to answer in the right format" from "learned to read the drawing":
  strict   = the official metric (number inside <answer></answer>)
  lenient  = last number anywhere in the text (forgives a missing tag)
  answered = strict parse succeeded
Also: paired exact McNemar tests between models on the same items, and sample
failures per kind.

  python analyze_outputs.py [--dir .] [--names base,grpo,dpo] [--show edge,pitch]
"""
import argparse, collections, json, math, os, re

from scoring import parse

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def lenient(t):
    p = parse(t)
    if p is not None:
        return p
    m = NUM.findall(t)
    return float(m[-1]) if m else None


def ok(p, a, tol=0.0051):
    return p is not None and abs(p - a) < tol


def mcnemar(x, y):
    """exact two-sided McNemar on paired booleans; returns (only_x, only_y, p)."""
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(1.0, p)


def load(d, name, split):
    f = os.path.join(d, f"outputs_{name}_{split}.jsonl")
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else None


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", default=".")
    a.add_argument("--names", default="base,grpo,dpo")
    a.add_argument("--show", default="edge,pitch")
    a.add_argument("--k", type=int, default=2)
    c = a.parse_args()
    names = c.names.split(",")
    out = []
    P = lambda s="": (print(s), out.append(s))
    for split in ("test", "hard"):
        R = {n: load(c.dir, n, split) for n in names}
        R = {n: r for n, r in R.items() if r}
        if not R:
            continue
        P(f"\n## split: {split}\n")
        P("| model | strict acc | lenient acc | answered | acc when answered | median chars (unanswered) |")
        P("|---|---|---|---|---|---|")
        S = {}
        for n, r in R.items():
            st = [ok(parse(e["text"]), e["answer"], e.get("tol", 0.0051)) for e in r]
            le = [ok(lenient(e["text"]), e["answer"], e.get("tol", 0.0051)) for e in r]
            an = [parse(e["text"]) is not None for e in r]
            una = sorted(len(e["text"]) for e, x in zip(r, an) if not x)
            med = una[len(una) // 2] if una else "-"
            acc_ans = sum(s for s, x in zip(st, an) if x) / max(1, sum(an))
            S[n] = st
            P(f"| {n} | {sum(st)/len(r):.3f} | {sum(le)/len(r):.3f} | {sum(an)/len(r):.3f} | {acc_ans:.3f} | {med} |")
        P("\nper kind, strict (lenient):\n")
        kinds = sorted({e["kind"] for r in R.values() for e in r})
        P("| kind | n | " + " | ".join(R) + " |")
        P("|---|---|" + "---|" * len(R))
        first = next(iter(R.values()))
        for k in kinds:
            idx = [i for i, e in enumerate(first) if e["kind"] == k]
            cells = []
            for n, r in R.items():
                s = sum(ok(parse(r[i]["text"]), r[i]["answer"], r[i].get("tol", 0.0051)) for i in idx) / len(idx)
                l = sum(ok(lenient(r[i]["text"]), r[i]["answer"], r[i].get("tol", 0.0051)) for i in idx) / len(idx)
                cells.append(f"{s:.2f} ({l:.2f})")
            P(f"| {k} | {len(idx)} | " + " | ".join(cells) + " |")
        P("\npaired exact McNemar (strict):\n")
        ns = list(R)
        for i in range(len(ns)):
            for j in range(i + 1, len(ns)):
                b, cc, p = mcnemar(S[ns[i]], S[ns[j]])
                P(f"- {ns[i]} vs {ns[j]}: only {ns[i]} right {b}, only {ns[j]} right {cc}, p = {p:.2g}")
        for k in c.show.split(","):
            for n, r in R.items():
                bad = [e for e in r if e["kind"] == k and not e["ok"]][: c.k]
                for e in bad:
                    t = e["text"].strip().replace("\n", " ")
                    P(f"\n[{split} {n} {k}] answer={e['answer']}  output: {t[-400:]}")
    open(os.path.join(c.dir, "analysis.md"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
