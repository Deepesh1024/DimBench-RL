"""Paired comparison of two eval_vllm.py runs on the same items (DimBench-RFQ decision rule, PREREG_RFQ.md).

  python compare.py --dir results_rfq --a grpo4b_rfq_tok512 --b base8b_tok1024 --split hard

Primary: mean partial-credit score, paired two-sided sign-flip permutation test on per-item score differences
(100,000 permutations, seed 0). Secondary: exact-match rate, exact two-sided McNemar. Also per-kind means.
"""
import argparse
import json
import os
import random

from analyze_outputs import mcnemar


def load(d, name, split):
    return [json.loads(l) for l in open(os.path.join(d, f"outputs_{name}_{split}.jsonl"))]


def sign_flip(diff, n_perm=100_000, seed=0):
    r = random.Random(seed)
    obs = abs(sum(diff))
    nz = [x for x in diff if x]
    hits = sum(abs(sum(x if r.random() < 0.5 else -x for x in nz)) >= obs - 1e-12 for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", default="results_rfq")
    a.add_argument("--a", required=True); a.add_argument("--b", required=True)
    a.add_argument("--split", default="test"); a.add_argument("--perms", type=int, default=100_000)
    a.add_argument("--split-b", help="B's split when it differs from A's, e.g. --split nist+ocr --split-b nist")
    c = a.parse_args()
    A, B = load(c.dir, c.a, c.split), load(c.dir, c.b, c.split_b or c.split)
    assert len(A) == len(B) and all(x["answer"] == y["answer"] for x, y in zip(A, B)), "runs are not on the same items"
    n = len(A)
    diff = [x["score"] - y["score"] for x, y in zip(A, B)]
    ma, mb = sum(x["score"] for x in A) / n, sum(y["score"] for y in B) / n
    p = sign_flip(diff, c.perms)
    only_a, only_b, pm = mcnemar([x["ok"] for x in A], [y["ok"] for y in B])
    print(f"{c.split}: {c.a} vs {c.b}" + (f" on {c.split_b}" if c.split_b else "") + f", n={n}")
    print(f"  mean score  {ma:.1%} vs {mb:.1%}  diff {ma - mb:+.1%}  sign-flip p = {p:.2g}")
    print(f"  exact       {sum(x['ok'] for x in A) / n:.1%} vs {sum(y['ok'] for y in B) / n:.1%}  "
          f"(only {c.a}: {only_a}, only {c.b}: {only_b})  McNemar p = {pm:.2g}")
    kinds = sorted({x["kind"] for x in A})
    print("  " + " | ".join(f"{k} {sum(x['score'] for x in A if x['kind'] == k) / sum(x['kind'] == k for x in A):.0%}"
                            f"/{sum(y['score'] for y in B if y['kind'] == k) / sum(y['kind'] == k for y in B):.0%}"
                            for k in kinds))


if __name__ == "__main__":
    main()
