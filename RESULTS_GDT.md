# GD&T on Real Drawings: Results

Two runs, both registered in [`PREREG_GDT.md`](PREREG_GDT.md): three models, 30 NIST sheets (219 feature control
frame lines, 25 sheets in the test parts), three conditions, 2048 tokens, greedy, one seed, on the L40S. The first run
(commit `800844a`) had a fault in the question; the rerun (commit `c7a2242`, `results_nist2/`) fixed it, as the
addendum registered before it ran. The rerun is reported first. Both runs stand as reported.

**In short:** no model reads GD&T well yet. The best mean score is 48%, by the untrained 8B with full-resolution
tiles. The fixed question removed the format problem completely, but not the cut-off answers: 27-70% of answers still
run into the token limit, and every one of them is a loop that repeats the same frame. That repetition, not the
question's wording, is what holds the 4B models down, and the first run's write-up blamed the wording too much. Under
the registered rule, the second training arm is **OCR**.

## Rerun with the corrected question (13 Dec 2026, `results_nist2/`)

**Checks.** The GPU machine's five code and label files match commit `c7a2242` by md5, all 41 sheet and PDF hashes
match `real/nist/md5.txt`, and all 495 saved answers rescore identically here with the committed scorer and keys.

Mean partial-credit score; exact match is 0% everywhere:

| model | image only | + OCR | + tiles | **test parts: image only** | **+ OCR** | **+ tiles** |
|---|---|---|---|---|---|---|
| untrained 4B | 12.8% | 13.2% | 14.2% | 14.2% | 16.2% | 15.8% |
| untrained 8B | 26.9% | 37.2% | **48.0%** | 29.0% | 38.7% | **46.2%** |
| GRPO 4B, run 2 | 14.9% | 21.6% | 22.1% | 17.1% | 22.5% | 23.9% |

Registered tests, paired two-sided sign-flip, on the 25 test sheets (the headline) and all 30 in brackets:

| comparison | untrained 4B | untrained 8B | GRPO 4B, run 2 |
|---|---|---|---|
| **O1** + OCR vs image only | +2.0, p = 0.65 (+0.5, p = 0.91) | +9.7, p = 0.17 (+10.3, p = 0.083) | +5.4, p = 0.16 (**+6.7, p = 0.045**) |
| **O3** + tiles vs image only | +1.6, p = 0.54 (+1.4, p = 0.55) | **+17.2, p = 0.021** (**+21.1, p = 0.0026**) | +6.8, p = 0.091 (**+7.2, p = 0.041**) |
| **O2** run 2 vs untrained 4B, image only | | | +2.8, p = 0.27 (+2.2, p = 0.38) |

- **O1:** OCR text does not help the untrained 4B, the model the rule names.
- **O3:** tiles do not help the untrained 4B either. They help the untrained 8B a lot (+17 points on the test sheets),
  and run 2 by about 7 points.
- **O2:** no regression from DimBench-RFQ training. Run 2 is 2.8 points above the untrained 4B on the test sheets.
- **Stop rule:** not met. No model is near 85%.
- **Training arm, by the registered rule:** the untrained 4B gained 2.0 points from OCR and 1.6 from tiles on the
  test sheets, so the second arm is **OCR**. Neither gain is distinguishable from zero, and the 8B gains far more from
  tiles, but the rule was fixed before the run so that the run could not choose it, and it stands.

### The cut-off answers are loops

| | answers with type names as keys | answers cut at the token limit | cut-off answers that are loops |
|---|---|---|---|
| first run (all 18 runs) | 374 of 495 | 218 | 188 of 218 |
| rerun (all 18 runs) | **0** of 495 | 239 | **239 of 239** |

The fixed question did what it was meant to: no answer uses a type name as a key any more. But the share of cut-off answers barely moved (untrained 4B: 52-70%, 8B: 27-47%, run 2: 36-57%), and
every cut-off answer in the rerun repeats frames it has already written, over and over, until the limit. So in the first
run the long format added length, but the repetition was there underneath it and is the main reason the 4B models
score so low. A model that loops on a frame it has read correctly still scores 0 for the sheet. The untrained 8B
copied the example record into 4 answers; that record matches no frame on any sheet, so it only costs those answers
the share of a false frame.

### What the finished answers show (a diagnostic, not a registered result)

Frames matched one to one with the key, over the answers that finished, the share of each field right:

| finished answers | sheets | frames matched | type (symbol) | zone | tolerance | modifiers | datums |
|---|---|---|---|---|---|---|---|
| all three models, all conditions | 135 | 622 | 49% | 61% | 79% | 53% | 53% |
| untrained 4B, image only | 9 | 27 | 59% | 52% | 70% | 30% | 37% |
| untrained 8B, image only | 16 | 70 | 43% | 77% | 74% | 69% | 64% |
| untrained 8B, tiles | 22 | 129 | 57% | 81% | 91% | 82% | 76% |
| run 2, image only | 13 | 48 | 44% | 38% | 67% | 44% | 31% |
| run 2, tiles | 18 | 79 | 53% | 47% | 62% | 28% | 44% |

Tolerance values are still read best. With the fixed question the symbol is read right about half the time (49%,
up from 36% in the first run), close to modifiers and datums (53% each). So the first run's finding that the symbol
is by far the hardest field was partly the question's doing: the type field is where the bad format bit. What the
generator needs to teach is the whole frame, symbol, modifiers and datum order alike, and the training needs to teach
stopping after the last frame.

### What this changes

1. **Repetition is the first thing to fix.** A training run on generated frames rewards answers that finish, so it
   should cut the loops. Until then, any comparison of 4B models on this set mostly measures how often they loop.
   A decoding change (a repetition penalty or a lower token limit) would hide the loops rather than fix them, so it
   is not used for the registered numbers.
2. **The two training arms are image only and image plus OCR**, as registered.
3. **The 8B with tiles is the reference to beat:** 46.2% on the test sheets.

## OCR and tiles together (14 Dec 2026, `results_nist3/`, exploratory)

Not pre-registered: run after the rerun, to decide the inputs for training. Same question, models and settings as the
rerun (commit `b11f20e`; the question, scorer and labels match `c7a2242` by md5), with the OCR text in the question and
the five tiled images together. All 165 answers rescore identically here. Paired against the same model's rerun
answers, sign-flip test:

| model | 25 test sheets | vs image only | vs + OCR | vs + tiles | all 30 sheets | vs image only |
|---|---|---|---|---|---|---|
| untrained 4B | 21.9% | +7.6, p = 0.21 | +5.7, p = 0.28 | +6.1, p = 0.33 | 24.7% | +11.9, p = 0.012 |
| untrained 8B | **55.3%** | **+26.3, p = 3e-05** | +16.6, p = 0.011 | +9.1, p = 0.17 | 47.0% | +20.2, p = 0.0029 |
| GRPO 4B, run 2 | 30.3% | **+13.2, p = 0.0047** | +7.8, p = 0.068 | +6.4, p = 0.13 | 27.5% | +12.6, p = 0.0018 |

- Together they help every model, more than either alone, and cut the loops: the untrained 8B hits the token limit on
  12% of test sheets, against 44% image only.
- On the test sheets run 2 is ahead of the untrained 4B (+8.4, p = 0.042), and the untrained 8B is ahead of run 2
  (+25.0, p = 4e-05).
- On all 30 sheets the 8B gains nothing from adding OCR to tiles (47.0% against 48.0%), so the 8B's +9.1 on the test
  sheets over tiles alone is not settled.

This is why the next training run uses the 8B with OCR and tiles. That choice is made from these numbers, so the
training run gets its own pre-registration with this condition's baseline (55.3% on the test sheets) as the number to
beat.

# First run (13 Dec 2026, `results_nist/`)

The rest of this file is the first run as written, with two corrections marked where the rerun showed the
explanation was wrong.

## Checks before reading the numbers

- The GPU machine's `scoring.py`, `eval_vllm.py`, `dimbench_rfq/questions.py`, `dimbench_rfq/real.py` and
  `real/nist/labels.json` match commit `800844a` by md5, and all 30 sheet images and 11 PDFs match `real/nist/md5.txt`.
- All 495 saved answers were rescored here with the committed scorer and keys: 0 differ.
- Run 2's weights were `out/grpo4b_rfq2_merged`, the same weights as the real set 2 results.

## Registered results

Mean partial-credit score (exact match is 0% everywhere except base8b with OCR: one sheet on all 30, one on test):

| model | image only | + OCR | + tiles | test parts: image only | + OCR | + tiles |
|---|---|---|---|---|---|---|
| untrained 4B | 13.4% | 16.6% | 20.0% | 14.9% | 15.4% | 21.1% |
| untrained 8B | 32.0% | 35.3% | 40.4% | 33.6% | 33.4% | 40.0% |
| GRPO 4B, run 2 | 17.5% | 21.6% | 28.2% | 17.0% | 22.7% | 30.7% |

Paired two-sided sign-flip tests (`compare.py`), 30 sheets, and the 25 test sheets in brackets:

| comparison | untrained 4B | untrained 8B | GRPO 4B, run 2 |
|---|---|---|---|
| **O1** + OCR vs image only | +3.2, p = 0.39 (+0.6, p = 0.88) | +3.2, p = 0.40 (-0.2, p = 0.96) | +4.1, p = 0.45 (+5.7, p = 0.27) |
| **O3** + tiles vs image only | +6.6, p = 0.075 (+6.3, p = 0.13) | +8.3, p = 0.15 (+6.5, p = 0.18) | **+10.7, p = 0.034** (**+13.7, p = 0.0079**) |
| **O2** run 2 vs untrained 4B, image only | | | +4.1, p = 0.32 (+2.2, p = 0.69) |

- **O1:** OCR text did not help any model detectably.
- **O3:** tiles helped every model on average. The gain is significant for run 2 only, not for the untrained 4B
  named in the rule.
- **O2:** no regression. Run 2 is 4.1 points above the untrained 4B; the rule only flags a drop of more than 5.
- **Stop rule:** not met. No model is near 85%.
- **Training decision:** the rule says the second training arm uses "whichever of OCR or tiles helped `base4b`
  more (OCR if neither did)". Tiles gained more for the untrained 4B on both the 30 and the 25 sheets (+6.6 and +6.3
  against +3.2 and +0.6), but neither gain is significant. Read by the size of the gain, the arm is tiles; read as
  "neither helped significantly", it is OCR. The rule did not say which reading applies, so both are stated here,
  and the choice is made in the next pre-registration, before any training.

## What went wrong: the question's type list

The question wrote the allowed types as `{"type": "position", "profile_surface", "profile_line", ...}`. That reads
like an object whose keys are the type names, and models answered with every type name as an extra key set to
`null`, about 15 lines per frame instead of 5:

| answers with type names as keys | image only | + OCR | + tiles |
|---|---|---|---|
| untrained 4B | 29 / 30 | 28 / 30 | 30 / 30 |
| untrained 8B | 11 / 30 | 9 / 30 | 11 / 30 |
| GRPO 4B, run 2 | 30 / 30 | 29 / 30 | 30 / 30 |

The scorer ignores extra keys, but the longer answers run into the 2048-token limit, and a cut-off answer has no
closing `</answer>`, so it scores 0. Most of them were also stuck repeating one frame: on image-only sheets, 42 of
the 48 cut-off answers wrote the same few frames again and again (a median of 13 to 14 frames written, 2 or 3 of
them different). 30-67% of answers hit the limit, depending on model and condition. The 8B, which mostly read the
question correctly, hit it less often, so part of its lead over the 4B models measures how they read the question,
not the drawing.

*Correction after the rerun:* the fixed question removed the type-name keys from every answer, but the share of
cut-off answers stayed about the same, and all of them were loops. The format made answers longer; the repetition is
what pushed them past the limit.

## What the finished answers show (a diagnostic, not a registered result)

Over the answers that were not cut off, frames matched one to one with the key, the share of each field right:

| finished answers | sheets | frames listed / in key | type | zone | tolerance | modifiers | datums |
|---|---|---|---|---|---|---|---|
| untrained 4B, image only | 10 | 37 / 37 | 31% | 44% | 81% | 53% | 62% |
| untrained 4B, tiles | 15 | 86 / 83 | 43% | 41% | 80% | 42% | 49% |
| untrained 8B, image only | 19 | 100 / 113 | 24% | 79% | 69% | 72% | 61% |
| untrained 8B, tiles | 21 | 112 / 126 | 37% | 65% | 86% | 84% | 78% |
| run 2, image only | 13 | 50 / 58 | 17% | 65% | 85% | 44% | 56% |
| run 2, tiles | 19 | 91 / 102 | 46% | 41% | 70% | 45% | 56% |

Tolerance values are read well, and the frame type (the symbol in the first cell) worst. That is the same split the
OCR engines showed on these sheets: the digits and letters come through, the GD&T symbols don't. A generator that
draws frames should therefore put its weight on the symbols. These rows cover only the sheets each model finished,
which differ by model, so they describe errors and don't rank the models.

*Correction after the rerun:* with the fixed question the symbol is right 49% of the time, close to modifiers and
datums (53%). The low type scores here were partly caused by the bad format.

## Also found: the loss used in earlier training runs

TRL 1.19.0 on the GPU machine defaults to `loss_type="dapo"`, and it was installed on 4 Dec 2026, before all four
earlier training runs (7-9 Dec). The training logs don't record the loss, so, assuming TRL was not reinstalled in
between, the runs reported as GRPO used TRL's default DAPO-style token-level loss, with GRPO's group-relative
advantages and no KL term (`beta=0.0`). `grpo.py` now prints its loss settings at the start of each run.

## Next (first run)

1. Done: the question was fixed and the rerun registered and run, above.
2. Done: the rerun decided the second training arm (OCR).
3. The frame generator, now aimed at whole frames and at stopping after the last one.

Files: [`results_nist/`](results_nist/) for the first run and [`results_nist2/`](results_nist2/) for the rerun
(`summary.md`, `results.jsonl` and the 18 answer files each).
