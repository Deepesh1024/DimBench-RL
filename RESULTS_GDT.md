# GD&T on Real Drawings: Baseline Results

The run registered in [`PREREG_GDT.md`](PREREG_GDT.md): three models, 30 NIST sheets (219 feature control frame
lines), three conditions, 2048 tokens, greedy, one seed. It ran on 13 Dec 2026 on the L40S from commit `800844a`.

**In short:** no model reads GD&T well yet. The best mean score is 40%, by the untrained 8B with full-resolution
tiles. The scores are also held down by a fault in the question: its list of frame types reads like a list of JSON
keys, and both 4B models answered that way. That bloated their answers past the token limit, so the registered
comparisons below are confounded, and a corrected rerun needs its own pre-registration.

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

## Also found: the loss used in earlier training runs

TRL 1.19.0 on the GPU machine defaults to `loss_type="dapo"`, and it was installed on 4 Dec 2026, before all four
earlier training runs (7-9 Dec). The training logs don't record the loss, so, assuming TRL was not reinstalled in
between, the runs reported as GRPO used TRL's default DAPO-style token-level loss, with GRPO's group-relative
advantages and no KL term (`beta=0.0`). `grpo.py` now prints its loss settings at the start of each run.

## Next

1. Fix the question so the type list can't be read as keys (one sentence naming the allowed values), and pre-register
   a rerun of the same three models and conditions before running it. These results stay as reported.
2. Decide the second training arm (tiles or OCR) in that pre-registration.
3. The frame generator, aimed at the symbols.

Files: [`results_nist/`](results_nist/) (`summary.md`, `results.jsonl` and the 18 answer files).
