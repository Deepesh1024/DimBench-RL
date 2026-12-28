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

## Addendum, 14 Dec 2026: the first GD&T training run (8B, OCR plus tiles)

Written before any model has trained on GD&T. The generated sheets exist; no model has seen them.

**A change from the plan above, stated plainly.** The plan above registered two runs: image only, and image plus OCR
(the arm the training-arm rule picked, [`RESULTS_GDT.md`](RESULTS_GDT.md)). This run is neither. It trains the 8B
model with OCR and tiles together, a condition first tried after the rerun (`results_nist3`, exploratory), where the
untrained 8B scored 55.3% on the 25 test sheets against 29.0% from the image alone. The choice was made after seeing
those numbers, so this run is compared with the untrained 8B in the same condition, not with the registered arms.
The two registered runs are not dropped: if they run later, they are reported as registered.

**The generator** (`dimbench_rfq/gdt.py`, written into `real/gdtgen/` by `make_gdt.py`). Parts come from the
DimBench-RFQ generator (blocks, shafts, flanges). Frames follow Y14.5 rules: form tolerances take no datum,
orientation needs one, runout and coaxiality refer to an axis, `Ø` zones go on axes and holes. They are sampled
with composite frames, projected zones, circled modifiers, datum modifiers, common datums such as `A-B`, `nX`
counts, size callouts above frames, notes below them (`2 SURFACES`, `4X INDIVIDUALLY`), and datum feature symbols
on edges or hung under a frame. Every symbol is drawn from lines and arcs, so no GD&T font is needed. Each frame
goes into empty space with a leader to a real edge or hole of the part. Only frames that were drawn are in the key,
one record per frame line, in the same `{type, zone, tol, modifiers, datums}` form as `real/nist`. Two layouts:

- **3D views (60%)**: one shaded isometric view with blue frames lying in the planes of the part, a header and a
  caption, no title block. This is how model-based (PMI) drawings present GD&T, and how every NIST sheet does.
  The layout was chosen after looking at three NIST test sheets (`ctc-02_p3`, `ftc-08_p2`, `ftc-10_p3`) and the
  type counts in the table above. The generator reads no NIST label, OCR text or image, and its sheets carry none
  of NIST's template text.
- **2D drawings (40%)**: the DimBench-RFQ orthographic sheets with black frames added outside the views, 30% of
  them printed and scanned.

The type mix is flatter than NIST's on purpose, so that the 10 types the NIST test parts use but its train parts
never show are learnt as well. The 3,000 training sheets carry 17,933 frame lines (1 to 13 a sheet, median 6): position 23%, surface profile 18%, perpendicularity 9%, and each of the other 11 types 4-5%. 30% of lines have a `Ø` zone, 20% a modifier after the tolerance and 11% a datum modifier or a common datum.

**Data.** `make_gdt.py --train 3000 --test 200` (seeds 41,000,000 and 42,000,000 plus the sheet number; the set is
rebuilt from them and is not in git). OCR with RapidOCR 1.4.4 on the same 2000 px renders as `real/nist`
(`python ocr_sheets.py gdtgen`), in a new environment on the GPU machine (onnxruntime 1.32.0), because the one that
made the committed NIST OCR was gone. Run again on the 30 NIST sheets, it finds 852 boxes to the committed 853; 836
(98.0%) are the same boxes and 798 (93.6%) the same boxes with the same text, so a few symbols are read differently
(for example `—034.8 - 35.2` as `034.8 - 35.2`). The committed NIST OCR is kept for every NIST evaluation; only the
generated sheets use the new environment. The SFT stage uses sheets 1000-2999 and the RL stage sheets 0-999, so the two
stages never train on the same sheet. Both mix in the 5 `nist@train` sheets at 10% of the items, as registered
above. The 25 test sheets are never used in training.

**Settings fixed by the memory tests** (L40S, 48 GB, 13 Dec, `out/smoke8b_*`): bf16 LoRA (r = 16 on the language
model's q, k, v and o projections). The 8-bit base ran out of memory in every test, because LLM.int8 adds fp16
buffers in every layer. GRPO with 2 prompts × 4 answers fits (39.3 GB peak, about 150 s a step). Three-step runs on the generated sheets
(14 Dec, `out/smoke8b_sft_gdt`, `out/smoke8b_dapo_gdt`): SFT 27.2 GB at about 29 s a step, DAPO 37.6 GB at about
80 s a step. 2 × 8 and 4 × 8 do
not, because TRL generates all of a step's answers at once and each one carries five images.

```
# 1. supervised warm start: 300 steps, batch 8, lr 2e-5 (about 3 hours)
python sft.py --model Qwen/Qwen3-VL-8B-Instruct --gen real:gdtgen@train+ocr+tiles --offset 1000 --n 2000 \
  --real nist@train+ocr+tiles --real-frac 0.1 --steps 300 --out out/sft8b_gdt
python serve/merge_lora.py --model Qwen/Qwen3-VL-8B-Instruct --adapter out/sft8b_gdt/final --out out/sft8b_gdt_merged
# 2. RL: DAPO loss with clip-higher, 400 steps (about 9 hours at the smoke-test pace, longer if answers grow)
python grpo.py --model out/sft8b_gdt_merged --gen real:gdtgen@train+ocr+tiles --n 1000 \
  --real nist@train+ocr+tiles --real-frac 0.1 --prompts 2 --gens 4 --steps 400 --max-new 2048 \
  --loss-type dapo --epsilon-high 0.28 --seed 0 --out out/dapo8b_gdt
python serve/merge_lora.py --model out/sft8b_gdt_merged --adapter out/dapo8b_gdt/final --out out/dapo8b_gdt_merged
```

Cut-off answers stay in the loss (no `--mask-truncated`). Masking them would hide the repetition loops, which were
the main failure on NIST, from the training signal.

**Evaluation**, greedy, 2048 tokens, as before:

```
python eval_vllm.py --gen real --splits nist@test+ocr+tiles,nist@test,gdtgen@test+ocr+tiles \
  --dir results_gdt8b --model <weights> --name <name> --max-new 2048
```

for `sft8b_gdt` and `dapo8b_gdt` (merged weights). `base8b` is also run on `gdtgen@test+ocr+tiles`; its NIST
numbers come from the committed `results_nist3` and `results_nist2` outputs.

**Registered test.** **T1:** `dapo8b_gdt` against `base8b` on `nist@test+ocr+tiles`, paired two-sided sign-flip
over the 25 sheets (`compare.py`). An improvement is claimed only if the mean gain is positive and p < 0.05.

**Also reported:** `sft8b_gdt` against `base8b` and `dapo8b_gdt` against `sft8b_gdt` (same test), to split what
SFT and RL each add. Answers cut at the token limit. Per-field accuracy on matched frames. Image-only `nist@test`,
to see whether the reading carries over without OCR and tiles. Generated test sheets, to show how well the
generator itself is learnt: a high score there and no gain on NIST means the generator does not transfer, and that
is the result.

**No tuning on the test sheets.** Only the final weights (step 400) and the SFT weights are run on the NIST sheets.
Intermediate checkpoints may be scored on the generated test sheets only. There are no reruns with other seeds or
steps chosen after the NIST scores are seen. If a run fails for a technical reason (out of memory, a crash), it
restarts with the same settings, and the failure is reported.

### Hardware note, 26 Dec 2026, written before this run started

The run moves from an L40S (48 GB) to an A100 (80 GB) that other people use at the same time
(`a100_8b/dRL_run8.sh`). The data, seeds, steps, losses, learning rates, token limits, test sheets and T1 are
unchanged. What differs:

- **Interruptions.** The run steps aside when the others need the card. It is then killed and carries on from its last
  complete checkpoint, saved every 10 steps, so up to 10 steps are computed again. The runner's log keeps every stop.
- **No merged copy on the disk before RL.** `grpo.py --merge` adds the SFT adapter into the 8B's weights in memory.
  This gives the same weights as `serve/merge_lora.py` (checked on a tiny model of the same architecture).
- **Memory fallback, fixed now.** If the RL stage runs out of its share of the memory (at most 44 GB), it carries on
  with `--gen-chunk 4`: a step's 8 answers are generated in two groups and joined before the loss, which is unchanged.
  No other setting may change.
- **OCR of the generated sheets, made again.** The files from the first GPU machine were not kept. They were made on a
  Mac with RapidOCR 1.4.4 and onnxruntime 1.32.0. On a check of 6 NIST sheets this gives the committed OCR exactly
  (199 of 199 boxes with the same text and place). The committed NIST OCR is still used for NIST.
- **A check of the scoring.** The untrained 8B is scored again on `nist@test+ocr+tiles` and `nist@test` on this
  machine, before training. T1 still uses the committed outputs, as registered. If the new score differs from the
  committed 55.3% by more than 2 points, the comparison with the new outputs is reported next to T1.

### Second note, 27 Dec 2026, written after the scoring software failed to start and before any score or training step

The first start on the A100 ended after the setup, at 13:34. The scoring software (vLLM 0.34.0) is only built for CUDA 13, and this server's
driver has CUDA 12.4. No answer was scored and nothing was trained. The data, seeds, steps, losses, learning rates, token limits, test sheets
and T1 are unchanged. What differs from the note above:

- **Scoring with vLLM 0.32.0, built for CUDA 12.9.** It uses the same torch (2.13.0) as the training. The committed answers of the untrained
  8B were made on another GPU, so the check of the scoring above (within 2 points of 55.3%) now also covers the version.
- **More memory allowed:** at most 66 GB instead of 44, because the card is empty. This changes only when the fallback `--gen-chunk 4` is needed
  and how many sheets are scored at once.
- **The untrained 8B may be scored after the training** if the scoring software fails again, so that the training does not wait for it.

### Third note, 27 Dec 2026, 21:15, written before any answer was scored and before any training step was saved

Part 1 was started four times between 19:58 and 20:55 and stopped each time for other people's jobs. It reached step 4 once; nothing was saved.
Changes, all technical. The data, seeds, steps, losses, learning rates, token limits, test sheets and T1 stay as they are.

- **Training pictures are made once and kept on the disk** (`KEEP_DATA`, `common.kept`). Making them took 13 minutes at every start. Checked on
  144 items of both parts: every picture and every text is identical, and two training steps of a tiny model give the same weights.
- **A checkpoint every 5 steps** instead of 10.
- **At most 45 GB in training and 40 GB in scoring**, so that dRL run 9 fits next to it. The scoring had failed because both runs took the empty card
  at the same moment, and because vLLM tried out the largest possible video at the start (`skip_mm_profiling`, no video allowed now).
- **The run steps aside only for a script or training run that is still there 10 seconds later**, and the log names it.
- **21:35, still before any answer was scored:** the scoring failed three more times, now because vLLM's helper for random sampling (FlashInfer) has to be
  compiled and the server's CUDA compiler is too old for it. It is switched off (`VLLM_USE_FLASHINFER_SAMPLER=0`). Answers are greedy and never use it.
