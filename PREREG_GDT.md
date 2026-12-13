# GD&T on Real Drawings: Pre-Registration of the Baseline

Written on 13 Dec 2026, after the answer keys and before any model has been asked the new question. Nothing has
been trained on GD&T yet; this run measures where the models start, from the image alone, with OCR text in the
prompt, and with the sheet cut into full-resolution quarters.

## Why

DimBench-RFQ's generator draws dimensions, hole callouts and title blocks but no feature control frames
(`docs/DIMBENCH_RFQ.md`), and engineers who looked at the project pointed out that real machining drawings carry
GD&T. Before writing a generator for it, the models are measured on real frames drawn by someone else.

## The set: `real/nist`

The 11 test-case drawings from NIST's PMI validation project (CTC 1-5, FTC 6-11): 30 sheets, all
ASME Y14.5-1994, in inches (CTC 1-5, FTC 6-9) and millimetres (FTC 10-11). They are dense: 2 to 14 frame lines per
sheet, isometric views with frames printed at an angle, composite frames, projected zones, compound datums such as
`H(M)-J(M)` and free-state modifiers.

One item per sheet, task `read_gdt`: list every frame line on the sheet. 219 lines in all:

| type | lines | | type | lines |
|---|---|---|---|---|
| position | 91 | | straightness, roundness, total runout, cylindricity | 2 each |
| profile of a surface | 71 | | profile of a line, angularity, coaxiality, symmetry | 1 each |
| perpendicularity | 22 | | | |
| flatness | 13 | | **zone** `dia` / `sph` / none | 90 / 1 / 128 |
| parallelism | 6 | | lines with a modifier after the tolerance | 58 |
| circular runout | 4 | | lines with a datum modifier or a compound datum | 18 |

**Labels.** Each record is `{type, zone, tol, modifiers, datums}`. They were drafted from NIST's own list of the
models' annotations (`CTC-FTC-Test-Cases.csv`, linked in `real/nist/labels.json`) and then checked against every
sheet, zooming into a 300 dpi render wherever a symbol was unclear. A second person has not reviewed them yet. The
key follows what each sheet prints. Notes (`4X INDIVIDUALLY`, `2 SURFACES`, `ALL AROUND`), projected-zone heights,
per-unit-length bases and datum feature symbols are not asked for. Where the sheets and NIST's list differ:

| part | sheets | NIST list | difference |
|---|---|---|---|
| FTC 7 | 25 | 26 | NIST lists `position ∅.05 A B C` twice; the sheets print it once |
| FTC 8 | 34 | 32 | the sheets have a 10X composite `∅.04(M) D B C / ∅.02(M) D B C` that NIST does not list |
| FTC 9 | 31 | 30 | one more `position ∅.03 A B C` on the sheets; the `.140 ±.008` frame prints `.010` with no `∅` where NIST has `∅.01` |
| FTC 10 | 40 | 38 | `∅0.8 A B C` and `∅1.2 A B C` appear on two views (counterbores at surfaces F65 and F81), NIST lists them once; straightness prints `0.2 / 15` where NIST has `0.1 / 15` |

The other seven parts match NIST's list exactly. A frame that a part shows on two sheets is in both sheets' keys,
because each sheet is asked on its own.

**Scorer** (`scoring.score_gdt`). Frames are matched one to one, greedily on the share of five fields right:
type (with common synonyms such as `true position`, `concentricity`, `circularity`), zone, tolerance value (exact,
because a ±0.005 window would accept the wrong inch tolerance), modifiers (any order) and datums (in order, with
`Ⓜ` and `(M)` equal). The item score is the matched total over the larger of the two list lengths, so missing and
invented frames both cost.

## Conditions

- **Image only** (`--splits nist`): the sheet at 1400 px on its long side, as for the other real sets.
- **Image plus OCR** (`--splits nist+ocr`): the same image, and the question adds every text box found by
  RapidOCR 1.4.4 on the 2000 px render, as `text @(x,y)` with the centre on a 0-1000 grid, top to bottom, with a
  warning that OCR misreads symbols. The OCR output is committed (`real/nist/ocr/`), so every model reads the same
  text. On these sheets it reads tolerance values and datum letters fairly well and GD&T symbols badly: the
  position symbol comes out as `中`, a circled M as `@`, the diameter sign as `0` or `Q`, and frames printed at
  an angle are often merged or missed.
- **Image plus tiles** (`--splits nist+tiles`): five images, the sheet at 1400 px and then its four quarters cut
  from the 2000 px render with 8% overlap, so a frame reaches the model at full resolution. This is the cheapest
  form of what detect-then-read pipelines do (Khan et al., arXiv 2505.01530 and 2506.17374: a rotated-box detector
  crops each annotation, a parser reads the crop). About 4,850 image tokens a sheet against about 1,480 for one
  image, so it costs three times the prompt.

## Train and test parts, fixed now

`labels.json` fixes a split before any model has seen the sheets. The **train** parts (CTC 1, CTC 4, FTC 6: 5
sheets, 40 frame lines) may later be mixed into training; the other **8 parts (25 sheets, 179 lines) are only ever
tested** (`nist@test`). Ten frame types in the test parts never appear in the train parts (runout, cylindricity,
symmetry, angularity and others). All 11 parts share NIST's sheet template, so this split measures new parts, not
new drawing styles; a second GD&T source with its own template is needed for that and is not yet available (the
open-hardware sets have no feature control frames).

## Models and settings

`base4b` and `base8b` (untrained), and `grpo4b_rfq2` (run 2, the published model, never trained on frames), each
in all three conditions, at 2048 tokens because the longest key has 14 records, greedy, one seed:

```
python eval_vllm.py --gen real --splits nist,nist+ocr,nist+tiles,nist@test,nist@test+ocr,nist@test+tiles \
  --dir results_nist --model <weights> --name <name> --max-new 2048
```

Every number is reported on all 30 sheets and on the 25 test sheets, which run as their own splits (decoding is
greedy, so they repeat the same answers on a subset). The `@test` numbers are the ones later training runs are
compared against.

## What is decided in advance

- **O1 (does OCR help the untrained model?)** `base4b` on `nist+ocr` against `base4b` on `nist`, paired two-sided
  sign-flip over the 30 sheets (`compare.py`). Same test for `base8b` and `grpo4b_rfq2`, reported, not decisive.
- **O3 (does resolution help?)** `base4b` on `nist+tiles` against `base4b` on `nist`, same test, and the same for
  the other two models. If tiles beat OCR for `base4b`, the training runs use tiles instead of OCR as the second arm.
- **O2 (did DimBench-RFQ training hurt?)** `grpo4b_rfq2` against `base4b`, image only. A drop of more than 5
  points is reported as a regression from training on drawings without frames.
- **Training decision.** Two RL runs go ahead whatever O1 and O3 show: image only, and image plus whichever of OCR
  or tiles helped `base4b` more (OCR if neither did), because training can teach a model to use extra input it
  ignores untrained. If every model is already above 85% image only, the generator work stops and this result is
  reported as is.
- **Also reported:** per-field accuracy on matched frames (type, zone, tolerance, modifiers, datums), frames listed
  against the 219 in the key, the commonest symbol confusions, and scores per part. 30 sheets from 11 parts is a
  small set: per-part numbers rest on 1 to 5 sheets.
- **No changes after outputs are seen.** A label error found afterwards is reported on the committed labels first
  and the corrected labels second. A scorer fix for a way of writing a correct answer applies to every model, and
  both scores are reported.

## Training plan (details get their own addendum before the first run)

What the literature suggests (Reddit and paper notes, 13 Dec 2026) and what is already in the code:

- **Real sheets in training.** Synthetic frames from the generator plus the 5 `nist@train` sheets at 10% of the
  items (`grpo.py --real nist@train --real-frac 0.1`; a test split is refused). In chemical-structure recognition,
  about 10% real images moved a synthetic-trained Qwen2.5-VL from 0.15 to 0.37 exact match (arXiv 2608.09100).
- **Supervised warm start.** `sft.py` trains on generated items GRPO does not use, then RL starts from the merged
  weights. MechVQA (arXiv 2605.30794) reports 76.36 after SFT and 84.85 after RL on Qwen3-VL-4B.
- **Loss.** TRL 1.x defaults to `loss_type="dapo"`, so earlier runs that left it unset most likely already used
  DAPO's token-level loss; this is checked on the GPU machine (`python -c "from trl import GRPOConfig;
  print(GRPOConfig().loss_type)"`) and stated in the results. `grpo.py` now prints the loss settings at the start
  of every run and adds `--epsilon-high 0.28` and `--mask-truncated`, the rest of DAPO that TRL offers.
- **Blocking item:** the generator does not yet draw feature control frames. No GD&T training run starts until it
  does, and its addendum fixes the arms, steps and seeds first.

## Reproducing the inputs

The PDFs and renders stay out of git like the other real sets. `real/nist/md5.txt` lists the checksums of the 11
PDFs and the 30 renders; `python ocr_sheets.py nist --render` rebuilds the renders from the PDFs with PyMuPDF
byte for byte (checked on all 30), and `python ocr_sheets.py nist` reruns the OCR.

## Addendum, 13 Dec 2026: rerun with a corrected question

Written after the first run (results in [`RESULTS_GDT.md`](RESULTS_GDT.md), committed as `e78a400` before this
change) and before the rerun.

**Why.** The first run's question wrote the allowed types inside braces, `{"type": "position", "profile_surface",
...}`. Both 4B models answered nearly every sheet with each type name as an extra JSON key, the longer answers hit the
2048-token limit, and a cut-off answer scores 0. The registered comparisons were therefore confounded by how each
model read the question. The first run's results stand as reported; this rerun is a new, separate measurement.

**What changes: the `read_gdt` question text only** (`dimbench_rfq/questions.py`). It now names the five keys, gives
the types as a plain list of values, and shows the format of one record:
`{"type": "parallelism", "zone": null, "tol": 0.07, "modifiers": [], "datums": ["B"]}`. No frame on any NIST sheet
has that type and value, so copying the example earns nothing. The labels, scorer, images, OCR, tiles, models,
weights (`out/grpo4b_rfq2_merged` for run 2), 2048 tokens, greedy decoding and splits are all unchanged:

```
python eval_vllm.py --gen real --splits nist,nist+ocr,nist+tiles,nist@test,nist@test+ocr,nist@test+tiles \
  --dir results_nist2 --model <weights> --name <name> --max-new 2048
```

**Registered tests.** O1, O2 and O3 exactly as above, on `results_nist2`, on both the 30 and the 25 test sheets.
The headline numbers are the 25 test sheets.

**Training-arm rule, made unambiguous.** The first rule ("whichever of OCR or tiles helped `base4b` more, OCR if
neither did") did not say whether "helped" needs significance. For this rerun: the second training arm is **tiles**
if `base4b`'s mean gain from tiles on `nist@test` is larger than its mean gain from OCR, otherwise **OCR**, whatever
the p-values. The first run does not decide the arm.

**Also reported:** answers that use a type name as a key, answers cut at the token limit, answers that repeat one
frame, answers containing the example record, per-field accuracy on matched frames, and a side-by-side table of the
first run and the rerun for every model and condition (descriptive only; the two runs differ in the question).

**No further changes to the question after this rerun.** If format problems remain, they are reported as a result:
they would be a reading failure the training has to fix, not a prompt to tune.
