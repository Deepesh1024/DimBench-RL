# DimBench-RFQ on Real Drawings: First Test

Every number in [`RESULTS_RFQ.md`](RESULTS_RFQ.md) comes from drawings our own generator made. This is the first
check on drawings it did not make: real machining drawings that open-hardware projects send to machine shops.

## The set

10 drawings (12 sheets) and 35 questions, asked with exactly the prompts the model was trained on.

| source | licence | sheets |
|---|---|---|
| [Jubilee toolchanger](https://github.com/machineagency/jubilee) (machined parts) | CC BY 4.0 | 11: Z plate, corner plate, crossbar, left and right motor plates, pulley hub, threaded tool ball, twist-lock pin, tool plate, two side panels |
| [LulzBot AO-101](https://download.lulzbot.com/AO-101/hardware/mechanical/y_axis_plates/) | CC BY-SA 3.0 | 1: bed plate |

These are SolidWorks drawings with ordinate dimensions, `∅` and depth symbols, fits such as `H7/g6`, US and ISO
habits mixed, and title blocks that leave most fields empty: nothing like the generator's sheets. The answer keys
are in [`real/oshw/labels.json`](real/oshw/labels.json): drafted from each sheet and its embedded PDF text, then
checked by hand against the drawing. Only unambiguous tasks are labelled:

| task | items | notes |
|---|---|---|
| `read_title` | 12 | a field that is not on the sheet must be answered `null`; fields the sheet does not settle (a list of material options, a projection that is not shown) are not scored |
| `read_callouts` | 10 | every hole and thread callout line, exactly as printed |
| `extract_envelope` | 9 | length and width accepted in either order |
| `extract_holes` | 4 | only sheets where every hole is called out with its count |

`read_dims` is left out: ordinate zeros and stacked tolerances such as `6.0 (+0.1 / 0.0)` have no single "as
printed" string, so it would measure formatting rather than reading. The sheets themselves are not in git; see
`real/oshw/labels.json` for the source of each.

## Results

Mean partial-credit score over the 35 items:

| model | all | `read_title` | `read_callouts` | `extract_envelope` | `extract_holes` |
|---|---|---|---|---|---|
| untrained 4B | 74.5% | 59% | 81% | 94% | 62% |
| untrained 8B | 67.5% | 52% | 78% | 82% | 54% |
| **GRPO 4B** (stages 1-2) | **75.6%** | 60% | 83% | 91% | 69% |

- **GRPO 4B vs. untrained 8B:** +8.1 points, sign-flip p = 0.055. Not shown at p < 0.05.
- **GRPO 4B vs. untrained 4B:** +1.1 points, p = 0.54. **Not shown.**

**Two scorer changes after seeing these outputs, both about symbols.** The models wrote the depth symbol `↧` as
other glyphs (`▼`, `⊥`, `▷`), and the 8B wrote the diameter sign as `Φ`, so correctly read callouts such as
`Ø2.5 ↧ 10.00` scored 0. The scorer now treats those glyphs like `↧` and `Ø`. Before the changes the scores were
70.1% / 64.1% / 71.2% (4B / 8B / GRPO 4B). Neither change affects any synthetic result.

With 35 items, read these as a first signal, not a measurement.

## What it says

**1. The synthetic training gain mostly does not reach real drawings.** GRPO added 10 points on synthetic `test`
and about 1 point here. It did not hurt either: the only drop is one envelope item (94% to 91%). What the synthetic curriculum taught
(our sheet layout, our callout style) is not yet what real sheets need.

**2. The 4B scores higher than the 8B on these real drawings, trained or not, but 35 items are too few to be sure**
(+7.0 points untrained, +8.1 trained; neither is significant). The 8B got the pulley hub's envelope wrong and invented more title
values (41 against 32-33 for the 4Bs). Whatever lead there is was there before training.

**3. The biggest real-world failure: every model fills in fields that are not on the drawing.** Most of these
title blocks have no revision, finish, drawing number or general tolerance. All three models almost never answer
`null`; they fill the field with whatever text is nearby:

| field left empty on the sheet | sheets | GRPO 4B filled it with something | examples |
|---|---|---|---|
| finish | 12 | 10 | "Break all sharp edges", "Machined MIC6" |
| revision | 12 | 9 | a date such as "12/3/2021", "V4" from the title |
| general tolerance | 11 | 8 | a stray dimension ("0.127", "+0.20 -0.05"), "Dimensions are in mm" |
| drawing number | 5 | 5 | the sheet size "A", "SHEET 1 OF 1" |

The untrained 4B and 8B do the same. The cause is in the training data: every synthetic sheet has every title
field filled, so `null` was never the right answer. For quoting this is the failure that matters most: a model
that reports a finish or a tolerance the customer never specified hides exactly the missing information a
quotation engineer has to go back and ask for.

**4. Reading callouts mostly works; telling callouts from dimensions does not always.** Callouts on the plates are
read almost perfectly (`3 x ∅ 4.30 THRU ALL`, `M4x0.7 - 6H THRU ALL`). Errors come from deciding what counts as a
callout: on the LulzBot bed plate, whose ordinate dimensions are drawn on jogged leaders, the GRPO 4B listed 17
ordinate dimensions as callouts; on the twist-lock pin it listed diameter dimensions (`Ø5.00 g6`, `K7`).

**5. Hole tables are the weakest task** (54-69%), mostly from counting: real drawings call out each hole
separately rather than as `7X`, so the model has to group and count them itself.

## Run 2: training `null` (9 Dec 2026)

Run 2 trains the same 4B with the same settings on new synthetic data, as registered in the
[addendum to `PREREG_RFQ.md`](PREREG_RFQ.md#addendum-9-dec-2026-run-2) before training:

- some title-block cells are left empty, and the answer key says `null` for them;
- decoy text sits near the title block: dates, `Sheet 1/1`, `Size A3`, drafter initials, extra notes;
- some blocks get a single large bore.

The `read_title` question also gains one sentence: "Use null for any field that is not on the drawing." That
sentence alone could stop some of the invented values. So all four models were re-run on this set with the new
question (`results_real2/`), and run 2 is compared only with those re-runs.

| model | all, old question | all, new question | `read_title` | `read_callouts` | `extract_envelope` | `extract_holes` | invented title values, old → new question |
|---|---|---|---|---|---|---|---|
| untrained 4B | 74.5% | 81.7% | 83% | 81% | 91% | 60% | 33 → 12 |
| untrained 8B | 67.5% | 80.9% | 91% | 78% | 82% | 54% | 41 → 8 |
| GRPO 4B, run 1 | 75.6% | 84.1% | 85% | 83% | 91% | 69% | 32 → 11 |
| **GRPO 4B, run 2** | | **87.7%** | **93%** | 84% | 91% | **75%** | **4** |

The task columns are for the new question. Invented values are counted out of the 53 scored title fields that are
empty on the sheet.

- **Run 2 vs. untrained 4B (R1, the pre-registered test):** +6.0 points, sign-flip p = 0.0081. **Holds.** Exact
  match is 60.0% vs. 42.9%: run 2 alone gets 7 items fully right, the untrained 4B alone 1 (McNemar p = 0.07).
- **Run 2 vs. run 1:** +3.6 points, p = 0.048.
- **Run 2 vs. untrained 8B:** +6.8 points, p = 0.096. Not shown.

**What the extra sentence did, and what training added.** Asking for `null` was most of the fix. It cut invented
values from 32-41 to 8-12 for every model and raised the 8B by 13 points. Training on empty cells and decoys cut
them again, from 11-12 to 4: none on revision, drawing number, mass or roughness, 3 on finish, 1 on general
tolerance. Of run 2's lead over the untrained 4B, about 60% comes from the 12 title items and the rest from the
other 23, mostly two hole tables (Z plate, tool ball) and the Z plate envelope.

**A new failure: run 2 over-uses `null` a little.** On 2 of 34 title fields that do hold a value, it answered
`null`. Both are the part title, on the crossbar (`041-CRS-02-xxx-xxx`) and the twist-lock pin (`Twist Lock`).
The untrained models never do this, and run 1 did it once. The training title is always filled, so the model is
applying "`null` when unsure" to a field it was never taught to leave empty.

**Caveats.**

- These are the same 12 sheets on which the empty-field failure was found and the fix was designed. Run 2 is
  therefore not tested on drawings it was blind to, and a fresh real set is needed to confirm the gain.
- Results on 35 items are noisy. Between the two evaluations, the untrained 4B changed 2 of its 23 non-title
  answers on identical questions.
- The real-set outputs were first scored on the GPU machine with a copy of `scoring.py` that lacked the symbol
  fixes described above. They were re-scored with the committed scorer, which moved every model up by 3.4-4.4
  points. R1 did not change (p = 0.0081 both times); run 2 vs. the 8B moved from p = 0.17 to 0.096.

## Real set 2: 34 new drawings, labelled before any model saw them (10 Dec 2026)

Set 1 was used to find the empty-field failure and to design run 2, so it cannot test run 2 fairly. Set 2 can:
34 single-part machining drawings from 6 open-hardware projects that are not in set 1, 113 questions. Every answer
was checked by hand against its drawing and committed (`59fed9a`), and the test was registered in an
[addendum to `PREREG_RFQ.md`](PREREG_RFQ.md#addendum-10-dec-2026-real-drawing-set-2) (`034b5c3`) before any model
was run.

| project | licence | sheets |
|---|---|---|
| ShapeOko v1 desktop CNC | CC BY-SA 3.0 | 4 |
| OpenPocket v0 aluminium enclosure | CERN-OHL-P v2 | 2 |
| ArcBlue HMT Lite telescope mount and focuser | CERN-OHL-S v2 | 7 |
| PolyVent educational ventilator | CERN-OHL-S v2 | 7 |
| Adaptable three-pin skull clamp | CC BY 4.0 | 7 |
| Asimov v1 humanoid robot | CERN-OHL-S v2 | 7 |

The sheets are harder than set 1's: inch dimensions in brackets next to metric ones, Chinese GB-style callouts
(`完全贯穿`, `3-M5 120°均分`), decimal commas, stacked tolerances, and holes called out one at a time. The
questions are the ones run 2 was evaluated with on set 1. One sentence is added to the hole question on this set
only, "Use null for depth if the drawing does not give it.", which no model was trained with.

### Results

Mean partial-credit score over the 113 items, on the committed labels:

| model | all | `read_title` | `read_callouts` | `extract_envelope` | `extract_holes` | exact match |
|---|---|---|---|---|---|---|
| untrained 4B | 57.9% | 75% | 49% | 59% | 41% | 9.7% |
| untrained 8B | 57.5% | 79% | 45% | 60% | 36% | 11.5% |
| GRPO 4B, run 1 | 62.9% | 76% | 50% | 60% | 67% | 9.7% |
| **GRPO 4B, run 2** | **63.9%** | 78% | 50% | 60% | **68%** | 8.8% |

| registered test | per item | per sheet (34 sheets) | |
|---|---|---|---|
| **S1:** run 2 vs. untrained 4B | +6.0 points, p = 0.00016 | +5.3, p = 0.0005; ahead on 21, behind on 3 | **Holds** |
| **S2:** run 2 vs. untrained 8B | +6.4 points, p = 0.019 | +6.0, p = 0.020; ahead on 16, behind on 9 | **Holds** |
| **S3:** run 2 vs. run 1 | +1.0 points, p = 0.20 | +1.2, p = 0.13 | Not shown |

Tests are paired two-sided sign-flip tests (`compare.py`); the per-sheet test averages each sheet's items first.

### What it says

**1. The trained 4B beats the untrained 8B on drawings it was never tuned on.** This is the first result in this
project on real drawings that played no part in building the training data, and S1 and S2 both hold, per item and
per sheet.

**2. The whole gain is in hole tables.** Run 2 scores 68% on `extract_holes` against 41% (untrained 4B) and 36%
(untrained 8B), and gets the number of hole groups right on 11 of 18 sheets against 5 and 6. Title, callout and
envelope scores are within 6 points across all four models. Part of the untrained models' gap is runaway output:
they hit the 1,024-token limit on 5 (4B) and 4 (8B) hole questions, while neither GRPO model was cut off.

**3. Run 2's extra training on empty fields does not show on new drawings.** Run 1 already scores 67% on hole
tables, so the gain comes from GRPO on the synthetic curriculum, not from what run 2 added. Run 2 invented 48 title
values against 57 for run 1, but the untrained 8B invented 47, so the registered expectation that run 2 invents
the fewest is not met. Run 2 does not over-use `null`: 4 of 104 filled title fields, under the 5% limit.

**4. The lead over the 8B depends on the project.** Per sheet, run 2 is far ahead on ShapeOko (+17.5) and
ArcBlue (+15.1), level on PolyVent and Asimov, and behind on OpenPocket (-8.7, 2 sheets). On Asimov no trained
model gains anything over the untrained 4B.

**5. Real drawings are much harder than set 1.** Scores fall from 81-88% on set 1 to 58-64% here, and only 9-12%
of answers are fully right. Callouts are the weakest reading task, around 50% for every model: the models list 6-8
strings per sheet where the key has 3. Of run 2's 160 extra strings, 95 are bare numbers (`.250`, `70.4`,
`18.80`), the rest notes, radii and angles. Telling a callout from a dimension, failure 4 on set 1, is now the
largest one.

**6. Projection is still guessed.** On the 32 sheets that show no projection symbol, every model answers `first`
on all 32 (run 1 and run 2 on 31).

### Two label errors, found after the outputs were seen

The registered rule is to report the committed labels first and corrected labels second.

- **Projection was scored where the sheet does not show it.** Set 1 does not score projection on such sheets; set
  2 asked for `null` on 32 of them. They are now ignored, as on set 1.
- **The two OpenPocket keys said `"Third-angle projection"`.** The question asks for `"first"` or `"third"`; all
  four models answered `"third"` and were marked wrong. The keys now say `"third"`.

| model | all, committed labels | all, corrected labels | `read_title`, corrected | invented title values, corrected (of 185) |
|---|---|---|---|---|
| untrained 4B | 57.9% | 60.7% | 84% | 28 |
| untrained 8B | 57.5% | 60.4% | 89% | 15 |
| GRPO 4B, run 1 | 62.9% | 65.7% | 85% | 25 |
| GRPO 4B, run 2 | 63.9% | 66.7% | 88% | 17 |

With the corrected labels S1 is +6.0 (p = 0.00011), S2 +6.3 (p = 0.021) and S3 +1.0 (p = 0.22); no conclusion
changes. Without projection, the untrained 8B invents the fewest title values (15), run 2 is next (17).

### Caveats

- One seed per model and greedy decoding; 113 items from 34 sheets, so per-project numbers rest on 2-7 sheets.
- Run 1's merged weights had been deleted on the GPU machine and were rebuilt from the archived adapter with
  `serve/merge_lora.py` before this run. The merge is deterministic, but the rebuilt weights were not compared
  with the originals.
- The scorer, questions and labels on the GPU machine were checked by md5 against the committed files before the
  run, and all 452 saved scores were re-checked here with the committed scorer.

Reproduce: `python summarize.py --dir results_oshw2`, `python compare.py --dir results_oshw2 --split oshw2 --a
grpo4b_rfq2_tok512 --b base4b_tok1024`, and `python real_checks.py --dir results_oshw2 --split oshw2` (add
`--relabel` for the corrected labels).

## Exploratory: dropping plain dimensions from callouts (16 Dec 2026, no model run)

Not registered. The rule was written after reading set 2's outputs, so the set 2 gain below is exploratory and
counts only if it holds on a real set that played no part in writing it.

Point 5 above found that the models list plain dimension values as callouts. `postprocess.py` drops answer strings
that are only a number, with an optional `R`, unit, tolerance or degree sign (`.250`, `70.4`, `R5`, `18.80 ±0.1`).
Strings with a diameter sign, thread, count, words or brackets are kept (`Ø6.35`, `[0.250]`, `4X Ø5.5`). It is
applied to the saved outputs and rescored; nothing is rerun.

| model | set 2, all (corrected labels) | set 2, `read_callouts` | set 1, all | synthetic `test` | synthetic `hard` |
|---|---|---|---|---|---|
| untrained 4B | 60.7% -> 63.8% | 49.4% -> 59.9% | 81.7% -> 81.9% | 79.6% -> 79.6% | 64.7% -> 64.7% |
| untrained 8B | 60.4% -> 61.8% | 45.0% -> 49.7% | 80.9% -> 81.3% | 82.0% -> 82.0% | 71.8% -> 71.8% |
| GRPO 4B, run 1 | 65.7% -> 68.2% | 49.9% -> 58.2% | 84.1% -> 84.3% | 89.8% -> 89.8% | 71.7% -> 71.7% |
| **GRPO 4B, run 2** | **66.7% -> 69.5%** | **50.5% -> 59.9%** | 87.7% -> 87.8% | 90.0% -> 90.0% | 72.3% -> 72.3% |

Synthetic columns are `results_rfq`; `results_rfq2` moves by at most 0.1 point. Across every set and model the rule
dropped no string that was in an answer key (69 strings dropped from run 2's set 2 answers). It does not change the
order of the models: run 2 still leads the untrained 8B on set 2, by 7.7 points instead of 6.3.

Where run 2 still loses points on set 2 (corrected labels, before the rule): callouts 45% of the lost points,
stock envelope 29%, hole tables 15%, title block 11%. On the envelope the model gives a feature's size as the
part's (a pocket depth as the height, a bore as the largest diameter). CADGlance already takes the envelope from
the STEP model when there is one.

Reproduce: `python postprocess.py --dir results_oshw2 --split oshw2 --labels real/oshw2/labels.json`, and the same
with `--dir results_real2 --split oshw --labels real/oshw/labels.json` and `--dir results_rfq --split test|hard`.

## What to change next

1. ~~**Train `null`**~~: done in run 2, above. Still to do: keep the title field from going `null`, either with
   empty-looking title cells that do hold a value or with a charge for a `null` where the key has a value.
2. **Real drawing conventions in the generator:** ordinate dimensioning, one callout per hole instead of `NX`,
   `∅` and depth symbols, dimensions on jogged leaders, inch alternates in brackets.
3. ~~**More real drawings, labelled before any model sees them.**~~ Done: real set 2, above. Next on real
   drawings: teach callout vs. dimension (set 2's biggest failure), and read the projection symbol or answer
   `null` when there is none.
4. Rerun this set after each change, alongside the synthetic `test` and `hard`.
