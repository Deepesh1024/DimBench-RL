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

**2. The 4B is level with or ahead of the 8B on real drawings, trained or not** (+7.0 points untrained, +8.1
trained; neither is significant with 35 items). The 8B got the pulley hub's envelope wrong and invented more title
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

## What to change next

1. ~~**Train `null`**~~: done in run 2, above. Still to do: keep the title field from going `null`, either with
   empty-looking title cells that do hold a value or with a charge for a `null` where the key has a value.
2. **Real drawing conventions in the generator:** ordinate dimensioning, one callout per hole instead of `NX`,
   `∅` and depth symbols, dimensions on jogged leaders, inch alternates in brackets.
3. **More real drawings, labelled before any model sees them.** 35 items cannot separate a few points from noise,
   and these 35 have now been used to design a fix. A fresh 150-200 questions would be a clean test.
4. Rerun this set after each change, alongside the synthetic `test` and `hard`.
