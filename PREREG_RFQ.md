# DimBench-RFQ Stages 1-2: Pre-Registration

Written on 8 Dec 2026, after the zero-shot baselines and before any GRPO run on DimBench-RFQ. The baselines are
reported here so that the comparison points are fixed in advance.

## What changed after the baselines, and why

Looking at the baseline outputs showed two scorer rules that marked correct readings as wrong. Both are fixed in
`scoring.canon()`, and the baselines were re-scored from their saved outputs with `rescore.py` (no model re-run):

- **Thread sizes with their tolerance class.** The drawing prints `M12x1.5-6g`; the answer key held `M12x1.5`.
  Both forms now count for the `thread` / `thread.size` fields.
- **Note wording copied around a value.** `Ra 1.6 UNLESS STATED`, `TOLERANCES PER ISO 2768-mH` and `Ra 0.8 µm` now
  count as `Ra 1.6`, `ISO 2768-mH` and `Ra 0.8`.

Wrong values still fail (`ISO 2768-H` for `ISO 2768-fH`, `M10x1.6g` for `M10x1`, `Ra 0.3` for `Ra 6.3`). The
`read_dims` and `read_callouts` string lists are unchanged: copying the exact printed text is the task there.

The fix raised the untrained 8B more than the untrained 4B (test mean score 80.1% → 82.0% vs. 79.1% → 79.6%), so it
makes the hypotheses below harder to meet, not easier.

## Baselines (1024 tokens, greedy, 500 items per split, re-scored)

| model | test mean score | test exact | hard mean score | hard exact |
|---|---|---|---|---|
| base2b | 38.7% | 16.0% | 19.4% | 4.4% |
| base4b | 79.6% | 37.2% | 64.7% | 16.4% |
| base8b | 82.0% | 41.4% | 71.8% | 23.8% |

The untrained 8B is ahead of the untrained 4B on both splits (test −2.4 points, sign-flip p = 0.017; hard −7.1
points, p = 5e-05). Every task kind gives the 4B non-zero reward, so **no supervised warm-up is needed** before GRPO.

## Hypotheses

- **H1:** `grpo4b_rfq` has a higher mean score than `base8b` on `test`.
- **H2:** `grpo4b_rfq` has a higher mean score than `base8b` on `hard` (unseen flange family, DIN-style bilingual
  sheet with the projection shown only as a symbol, scan noise).
- **H3:** `grpo4b_rfq` has a higher mean score than `base4b` on both `test` and `hard`.

## Metric and decision rule

- **Primary metric:** mean partial-credit score over the 500 items of a split (`scoring.item_score`).
- **Test:** `compare.py`, a paired two-sided sign-flip permutation test on per-item score differences (100,000
  permutations, seed 0). A hypothesis holds only if p < 0.05 and the GRPO model is ahead. Otherwise it is reported
  as not shown, whichever way the point estimate leans.
- **Secondary:** exact-match rate (score ≥ 0.999) with an exact two-sided McNemar test, and per-kind mean scores.

## Training and evaluation

- `MODEL=Qwen/Qwen3-VL-4B-Instruct NAME=grpo4b_rfq bash run_rfq.sh grpo`: LoRA GRPO, 400 steps, 4 prompts × 8
  generations, 512 new tokens, on `train` (4,000 items, blocks and shafts, English sheets). Rollouts use
  transformers generate, as in every earlier run. If 4 × 8 runs out of memory, the change is recorded here.
- Reward: `reward_correct` (partial credit, 0-1) plus `reward_format` (0.1 for a parseable JSON answer).
- `grpo4b_rfq` is evaluated at 512 tokens, its training budget. The baselines used 1024; none of the 4B or 8B
  runs hit that limit on more than 2% of items (mean output 85-97 tokens), so the smaller budget does not favour the
  GRPO model.

## Error analysis to report, whatever the outcome

Measured on the baselines already, and to be measured the same way on `grpo4b_rfq`:

| check | base4b test / hard | base8b test / hard |
|---|---|---|
| `Ø` strings read as `0` or `8` (read tasks) | 8/204, 55/268 | 0/204, 3/268 |
| `read_dims` answers that include callouts | 18/67, 39/89 | 44/67, 75/89 |
| projection field correct (`read_title`) | 71%, 60% | 71%, 60% |
| projection answered `first` (`read_title`) | 55/80, 83/83 | 55/80, 83/83 |
| `extract_holes`: right number of hole groups | 42/77, 66/89 | 41/77, 63/89 |
| `extract_profile`: right number of segments | 52/80, 49/77 | 51/80, 53/78 |
| turned parts not called `turned` (`extract_envelope`) | 3/38, 22/72 | 3/38, 46/72 |

On `hard`, where the projection is shown only as a symbol, both models answer `first` every time; their 60% is
the share of first-angle sheets, not reading.

**Shortcut checks.** The projection field is binary, and a constant `first` already earns 60% of it on `hard`, so
report how often each model answers `first` and the projection accuracy on each angle separately. Report the
mean number of records and list items per answer against the answer key, to catch padding or empty answers. Any task
kind where `grpo4b_rfq` scores more than 2 points below `base4b` is reported as a regression.

## What happens next

- If H1 and H2 hold, stages 1-2 pass their gate and the merged weights start stage 3.
- If H2 fails, the error analysis decides the targeted data for a second run (for example more scanned sheets with
  `Ø` callouts, or more turned parts with bolt holes), and this file gets a dated addendum before that run.
- Either way, the synthetic scores are reported next to the real-drawing test set once it exists.

## Addendum, 9 Dec 2026: run 2

- **Change:** Two generator changes and one question change (`dimbench_rfq/`):
  1. Optional title-block fields (`drawing_no`, `revision`, `finish`, `general_tolerance`, `mass`, `roughness` with p = 0.3; `material` with p = 0.1; `title` and `scale` always filled) set to `None`/`null` in the answer key, leaving the cell label printed and value blank, omitting corresponding `notes` lines and renumbering the rest, plus decoy text (`Date / Datum`, `Sheet 1/1`, `Size A3`, `Drawn` initials, and extra decoy notes).
  2. In `questions.py`, `read_title` appends `" Use null for any field that is not on the drawing."` (no other question changes).
  3. In `parts.py`, milled blocks add a single large through bore (`Ø16–40 mm`, `H7` fit with p = 0.5, `≥ 6 mm` wall on all sides) with p = 0.3, while flanges remain excluded from `train` and `test`.
  Train from `Qwen/Qwen3-VL-4B-Instruct` with run 1's exact settings (400 steps, 4 prompts × 8 generations, 512 tokens), so run 1 and run 2 differ only in the training data and that one `read_title` question line.
- **Data:** New splits are generated in `outrfq2/` (`4000` train, `500` test, `500` hard). The old `outrfq/` test and hard sets stay unchanged for direct comparison with run 1.
- **R1 (main):** On the 35 real questions (`real/oshw`), all asked with the new question (`results_real2/`), `grpo4b_rfq2` beats `base4b` (paired two-sided sign-flip `p < 0.05`). Report invented title values (non-null predicted values where the answer key is `null` on scored fields): run 1 had `32`.
- **R2:** On the old `outrfq` `hard` split, `grpo4b_rfq2`'s flange `extract_holes` score is at least `68%`, against `56%` in run 1.
- **R3 (guard):** On the old `outrfq` `test` split, `grpo4b_rfq2` is no more than `2` points below run 1's `89.8%` (i.e. `≥ 87.8%`).
- **Control:** Because adding `"Use null for any field that is not on the drawing."` to `read_title` alone may reduce invented values, `base4b`, `base8b`, and `grpo4b_rfq` are all re-run on the real set with the new question (`results_real2/`), and run 2's training effect is judged only against those re-runs.

## Addendum, 10 Dec 2026: real drawing set 2

Written after the answer keys for real set 2 were committed (`59fed9a`) and before any model has seen its drawings.
It tests run 2 on drawings that played no part in designing it: the run 2 result on set 1 was measured on the same
12 sheets where the empty-field failure was found.

- **Set:** `real/oshw2`, 34 single-part machining drawings from 6 open-hardware projects (ShapeOko v1, OpenPocket,
  ArcBlue HMT Lite, PolyVent, a three-pin skull clamp, Asimov v1), none of them in set 1. 113 items: 34
  `read_title`, 34 `read_callouts`, 27 `extract_envelope`, 18 `extract_holes`. Every answer was checked by hand
  against its drawing; `review.html` records the labelling decisions. The title items hold 217 scored fields that
  are empty on the sheet (answer `null`) and 104 that hold a value.
- **Questions:** the set 1 questions as used for run 2, `read_title` included with "Use null for any field that is
  not on the drawing." One sentence is added on this set only: `extract_holes` ends with "Use null for depth if the
  drawing does not give it." No model was trained with it. Set 1's 35 questions are unchanged.
- **Models and settings:** `base4b` and `base8b` at 1024 tokens, `grpo4b_rfq` (run 1) and `grpo4b_rfq2` (run 2) at
  512, greedy, with the same weights as `results_real2/`:
  `python eval_vllm.py --gen real --splits oshw2 --dir results_oshw2 --model <weights> --name <name> --max-new <tokens>`.
- **S1 (main):** `grpo4b_rfq2` has a higher mean score than `base4b` on `oshw2` (paired two-sided sign-flip,
  `compare.py`, p < 0.05). This repeats R1 on unseen drawings.
- **S2:** `grpo4b_rfq2` has a higher mean score than `base8b`.
- **S3:** `grpo4b_rfq2` has a higher mean score than `grpo4b_rfq`.
- **Invented and missing values:** for every model, report title fields answered with a value where the key is
  `null` (of 217), and fields answered `null` where the key holds a value (of 104). Run 2 is expected to invent the
  fewest. If run 2 answers `null` on more than 5% of filled fields (it did on 2 of 34, 6%, on set 1), the
  over-use of `null` is reported as an open failure.
- **Clustering check:** items from one sheet and one project are not independent, so the S1-S3 comparisons are
  also run on per-sheet mean differences (34 pairs) and reported per project. These are secondary; the decision
  rule stays the per-item test.
- **Also reported:** per-kind scores, exact match with McNemar, hole-group counts against the key, `hard`-style
  shortcut checks (empty or padded lists), and any task kind where run 2 is more than 2 points below `base4b`.
- **No changes after outputs are seen.** If a label error turns up, the result is reported on the committed labels
  first and on the corrected labels second. A scorer fix for symbol variants (as on set 1) applies to every model,
  and both before and after scores are reported.
