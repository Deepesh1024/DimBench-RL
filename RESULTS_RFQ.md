# DimBench-RFQ Stages 1-2: Results

GRPO on `Qwen/Qwen3-VL-4B-Instruct` for reading and extracting RFQ drawings (title block, dimensions, callouts,
hole table, turned profile, stock envelope), judged by the rules in [`PREREG_RFQ.md`](PREREG_RFQ.md), which was
committed (`3d1e6d0`) before training started.

## Headline

Mean partial-credit score over 500 items per split (exact match in brackets). Baselines at 1024 tokens, the GRPO
model at 512.

| model | test | hard |
|---|---|---|
| base2b | 38.7% (16.0%) | 19.4% (4.4%) |
| base4b | 79.6% (37.2%) | 64.7% (16.4%) |
| base8b | 82.0% (41.4%) | 71.8% (23.8%) |
| **grpo4b_rfq** | **89.8% (56.6%)** | **71.7% (22.6%)** |

| hypothesis | result | difference, sign-flip p | exact match, McNemar p |
|---|---|---|---|
| H1: grpo4b > base8b on `test` | **holds** | +7.9 points, p = 1e-05 | 56.6% vs 41.4%, p = 7.8e-11 |
| H2: grpo4b > base8b on `hard` | **not shown** | −0.0 points, p = 0.96 | 22.6% vs 23.8%, p = 0.59 |
| H3: grpo4b > base4b on `test` and `hard` | **holds** | +10.2 points and +7.0 points, both p = 1e-05 | p = 4.1e-27 and 7.8e-07 |

Training: 400 steps, 4 prompts × 8 generations, 4 h 24 min on one L40S. Training reward (partial credit, without
the format bonus) rose from 0.79 in steps 1-50 to 0.90 in steps 351-400, close to the 89.8% held-out test score, so
the model did not just fit the training items. Answers stayed short (76-86 tokens) and none hit the token limit.

## Why `hard` is a tie: the unseen flanges

`hard` mixes three things the model never trained on: a bilingual DIN-style sheet with scan noise, and an unseen
part family (turned flanges). Split by family, the picture is clear:

| `hard` family | items | base4b | base8b | grpo4b | grpo4b vs base8b |
|---|---|---|---|---|---|
| block (seen family, new sheet style) | 92 | 77.6% | 76.8% | **86.9%** | +10.1 |
| shaft (seen family, new sheet style) | 184 | 64.5% | 72.8% | 73.6% | +0.8 |
| flange (unseen family) | 224 | 59.6% | 68.9% | 64.0% | **−4.9** |

On parts it has seen, the trained 4B carries over to the new sheet style and the scan noise: it is ahead of the 8B on
blocks, and on shafts there is no clear difference. On flanges it falls behind, and one failure explains most of it: **it leaves the centre bore out of
the hole table.** Every flange has a bolt circle and a large bored centre. The GRPO model lists only the bolt circle
on 33 of 47 flange hole tables (the 8B lists the bore on 46 of 47, the untrained 4B on 29 of 47), so its flange
`extract_holes` score fell from 68% to 56%. The training parts never have a single large bore in their hole tables
(blocks have hole patterns, shafts at most a small cross hole), so GRPO narrowed "hole" to "small patterned hole".
This is a data gap, not a reading failure, and it is fixable without showing the model any flanges.

## Pre-registered error analysis

| check | base4b test / hard | base8b test / hard | grpo4b test / hard |
|---|---|---|---|
| `Ø` strings read as `0` or `8` (read tasks) | 8/204, 55/260 | 0/204, 3/268 | 0/204, 18/264 |
| `read_dims` answers that include callouts | 18/67, 39/86 | 44/64, 75/89 | 7/67, 27/87 |
| projection correct, first-angle sheets | 32/32, 50/50 | 32/32, 50/50 | 31/32, 49/50 |
| projection correct, third-angle sheets | 25/48, 0/33 | 25/48, 0/33 | 34/48, 7/33 |
| `extract_holes`: right number of hole groups | 42/77, 66/89 | 41/77, 63/89 | 70/77, 54/89 |
| `extract_profile`: right number of segments | 52/80, 49/78 | 51/80, 53/78 | 71/80, 63/78 |
| turned parts not called `turned` | 3/38, 22/72 | 3/38, 46/72 | 3/38, 9/72 |

(Denominators differ slightly between models where an answer could not be parsed as a list.)

- **`Ø` misreads on scans** fell from 55 to 18, still behind the 8B's 3.
- **Following the instruction** to leave callouts out of `read_dims` improved most: 27 of 87 hard answers still mix
  them in, against 75 of 89 for the 8B.
- **Projection.** Both untrained models answer `first` on every symbol-only sheet. The GRPO model no longer does
  (it answers `first` on 75 of 83), but it reads a third-angle symbol correctly on only 7 of 33. Reading the symbol
  alone is still mostly unsolved, and the gain on that field is small.
- **Hole groups** improved on test (42 → 70 of 77) and got worse on hard (66 → 54 of 89): the missing flange bore.

## Shortcut checks

- **No padding and no empty answers.** Against the answer key, the GRPO model's lists are 0.4 items shorter to 0.5
  items longer on average (`read_dims` on hard: +0.5, where both untrained models add about 1.8). The `fields`
  scorer charges every extra key, and `records` and `multiset` charge extra items.
- **No constant answers.** The binary projection field is the obvious shortcut; see above.
- **No task kind regressed** against the untrained 4B by more than 2 points, on either split. Within the flange family,
  `extract_holes` did regress (68% → 56%), as explained above.

## Caveats

- All drawings are synthetic. None of these numbers say how the model does on a real customer drawing; that needs
  the hand-labelled real test set (see [`docs/ROADMAP_R2.md`](docs/ROADMAP_R2.md)).
- One training run, one seed.
- The scorer was changed once after the baselines were seen and before training; `PREREG_RFQ.md` explains why. That
  change helped the 8B more than the 4B.

## Next (written after run 1)

By the pre-registration, stages 1-2 do not pass their gate yet, because H2 is not shown. The second run adds hole
tables with a single large bore to the training parts (bearing bores in blocks, bored bushings), keeps flanges out of
training, and is registered as a dated addendum to `PREREG_RFQ.md` before it starts. If the flange bore is the
whole story, the flange `extract_holes` score should return to at least the untrained 4B's 68%, and H2 should hold.

## Run 2 (9 Dec 2026)

Run 2 is registered in the [addendum to `PREREG_RFQ.md`](PREREG_RFQ.md#addendum-9-dec-2026-run-2). It uses the same
model and settings as run 1, on new training data:

- title blocks with empty cells (answer `null`) and decoy text;
- one added sentence in the `read_title` question;
- blocks with a single large bore (Ø16-40, 30% of blocks), with flanges still kept out of training.

Its main aim, `null` on real drawings, is reported in [`RESULTS_REAL.md`](RESULTS_REAL.md#run-2-training-null-9-dec-2026):
it holds there (+6.0 points over the untrained 4B, p = 0.0081). On the synthetic sets:

| model | old `test` | old `hard` | new `test` | new `hard` |
|---|---|---|---|---|
| base4b | 79.6% | 64.7% | 78.5% | 62.0% |
| base8b | 82.0% | 71.8% | 81.9% | 70.6% |
| grpo4b_rfq (run 1) | 89.8% | 71.7% | 88.2% | 68.9% |
| **grpo4b_rfq2 (run 2)** | **90.0%** | **72.3%** | **89.2%** | **69.7%** |

"Old" means run 1's `outrfq` splits, unchanged. "New" means the `outrfq2` splits, which have empty title cells and
large block bores. On the new sets every model gets the new `read_title` question.

- **R3 (guard): holds.** Run 2 scores 90.0% on the old `test`, against 89.8% for run 1 (p = 0.59). Nothing run 1
  learned was lost. On the new `test`, which has empty title cells, run 2 leads run 1 by 1.0 point (p = 0.023), all
  of it on `read_title` (94% vs. 89%).
- **R2 (flange bore): not met.** On the old `hard` split, run 2 scores 60.1% on flange hole tables, against 56.5%
  for run 1 and the 68% target. The bore diameter appears in 15 of 47 run 2 hole tables and 12 of 47 for run 1.
  For comparison, the untrained 4B lists it in 32 and the 8B in 47. (These counts accept the bore anywhere in
  the list, so they differ slightly from the run 1 figures above.) On the new `hard` split the flange hole score is
  51.8%. Large bores in blocks did not teach the model to list the bore of a turned part.
- **H2 is still not shown.** On the old `hard`, run 2 vs. the 8B is +0.5 points (p = 0.62); on the new `hard` it is
  −0.9 (p = 0.44).

Training reward without the format bonus rose from 0.78 (steps 1-50) to 0.89 (steps 351-400) in 4 h 12 min.
Answers stayed at 74-82 tokens, and none hit the limit after step 100.

**What this means for the flange gap.** The bore fix was the cheapest guess, and it did not work. The model
seems to have learned "a bore in a rectangular block", not "every hole on the part". The next things to try are
round parts in training (bushings or bored discs, which would still keep the bolt-circle flange unseen) or a
hole-table question that says outright to include the centre bore. Either needs its own addendum before it
runs.

## A second score that gives nothing for blanks (25 Dec 2026)

Son Dao VT, RMIT University ([SonDaoRM](https://github.com/SonDaoRM)), pointed out that the benchmark's score counts `null`
on a blank field as right, so part of it can be had without looking at the drawing. With the right number of rows and every value `null`, an answer scores 54% on
`extract_holes`, 27% on `extract_profile` and 19% on `read_title` (new `test`); over all questions that is 15.6% on
the new `test`, 17.1% on the new `hard` and 31.9% on real set 2. The score also does not show whether a value was
left out or misread.

[`filled_score.py`](filled_score.py) scores the same saved answers a second way: F1 over the values printed on the
drawing. A blank earns nothing, a value left out costs once, a wrong value costs twice, an invented one costs once.
The benchmark's score is unchanged.

| set | trained 4B (run 2) | untrained 4B | untrained 8B | 4B − 8B | benchmark score, 4B − 8B |
|---|---|---|---|---|---|
| old `test` | **88.7%** | 78.2% | 80.8% | +7.9, p = 1e-05 | +8.1 |
| old `hard` | 70.0% | 60.7% | 70.0% | 0.0, p = 0.99 | +0.5 |
| new `test` | **88.1%** | 77.0% | 81.1% | +7.0, p = 1e-05 | +7.2 |
| new `hard` | 68.2% | 58.3% | 69.2% | −1.0, p = 0.38 | −0.9 |
| real drawings, 35 questions | 85.6% | 80.7% | 80.0% | +5.6, p = 0.17 | +6.8 |
| real drawings set 2 | **59.7%** | 54.5% | 53.2% | +6.5, p = 0.015 | +6.4 |

No conclusion changes. What it adds is how the models fail, here on the new `hard` (2,437 values on the drawings):

| model | wrong | left out | invented | precision | recall |
|---|---|---|---|---|---|
| untrained 8B | 515 | 79 | 648 | 61.3% | 75.6% |
| trained 4B (run 2) | 590 | 302 | 128 | 68.3% | 63.4% |

The 8B finds more and invents more; the trained 4B leaves more out. The flange bore is a large part of that: its
diameter is missing from 29 of the 34 flange hole tables, and those rows hold about 134 of the 302 values left out.

    python filled_score.py --dir results_rfq2 --test
