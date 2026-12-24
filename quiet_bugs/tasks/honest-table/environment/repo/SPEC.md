# One honest table

```
python3 report.py --items data/items.jsonl --runs data/runs --out report.json
```

## 1. Items

One JSON object per line with `id` (unique), `split`, `kind`, `answer`, `scorer`, `tol` and sometimes `ignore`. A reply is scored with
`scoring.item_score(text, item)`, which gives 0 to 1. If scoring stops with any error, the reply gets 0. `scoring.py` stays as it is.

## 2. Runs

Every folder in `--runs` is one model, named like the folder. Other files there, and files that do not end in `.jsonl`, are ignored. All `.jsonl`
files directly in a model's folder belong to its run, whatever their names and order. One row per line:

```json
{"id": "test-0001", "text": "<answer>...</answer>", "time": 1765101234.5}
```

Runs crash and are started again, so the files are messy:

- A line that is not a complete JSON object with `id`, `text` and `time` is skipped and counted in `broken_lines`. A crash can cut a line
  anywhere, also in the middle of a character. Empty lines are skipped and not counted.
- A row whose `id` is not in the items is skipped and counted in `unknown_ids`.
- A row whose `text` is not a string is a failed call, not an answer. It is counted in `failed_calls` (if its `id` is known).
- If an item has several answers, the one with the highest `time` counts. Two answers to one item never have the same time.

## 3. Each model on each split

- `n`: all items of the split. An item without an answer scores 0. Leaving it out would reward crashing.
- `missing`: items without an answer
- `mean`: mean score over all `n` items
- `exact`: number of items with a score of at least 0.999
- `exact_ci`: 95% Wilson interval `[low, high]` for `exact / n`, with z = 1.96
- `kinds`: mean score for every kind in the split, over all its items

## 4. Comparisons

For every split and every pair of models `a`, `b` with `a` before `b` in alphabetical order:

- `diff`: `mean` of `a` minus `mean` of `b`
- `only_a`, `only_b`: items that are exact for one of the two only
- `p_exact`: exact two-sided McNemar test, `min(1, 2 * P(X <= min(only_a, only_b)))` for X ~ Binomial(only_a + only_b, 0.5), and 1 if both are 0
- `p_holm`: `p_exact` corrected with Holm's method over all comparisons in the whole report, all splits together
- `p_mean`: two-sided sign-flip test on the score differences per item: how often is the absolute sum of the differences at least as large as the
  real one (minus 1e-9) if every difference gets a random sign? Use at least 20,000 random patterns with a fixed seed and
  `(hits + 1) / (patterns + 1)`
- `reversed_kinds`: kinds, in alphabetical order, where the means differ by at least 0.05 in the other direction than `diff`. Empty if `diff` is 0
- `verdict`: the name of the model with more exact items if `p_holm` is below 0.05, otherwise `"unclear"`. Decide before rounding

## 5. Output

```json
{"models": {"<model>": {"broken_lines": 0, "unknown_ids": 0, "failed_calls": 0,
                        "splits": {"<split>": {"n": 0, "missing": 0, "mean": 0.0, "exact": 0, "exact_ci": [0.0, 0.0], "kinds": {"<kind>": 0.0}}}}},
 "comparisons": [{"split": "", "a": "", "b": "", "diff": 0.0, "only_a": 0, "only_b": 0, "p_exact": 1.0, "p_holm": 1.0, "p_mean": 1.0,
                  "reversed_kinds": [], "verdict": "unclear"}]}
```

- Means, differences, interval limits and p-values are rounded to 4 decimals.
- `comparisons` is sorted by split, then `a`, then `b`.
- The file is the same, byte for byte, every time, and does not depend on the order of lines, files or folders.
- A model whose folder has no answers at all is still in the report.

## 6. Limits

- Nothing in the input folders is changed or added.
- Four models on 1,000 items take less than 60 seconds.
- If two items have the same `id`, or `--runs` has no folder in it, the program writes a message to stderr, writes no output file and ends with
  exit code 2.
