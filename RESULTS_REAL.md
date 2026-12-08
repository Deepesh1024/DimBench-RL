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

## What to change next

1. **Train `null`:** synthetic title blocks with empty cells, and decoy text that looks like a value (edge notes,
   dates, sheet size letters, "SHEET 1 OF 1"). Score a correct `null` and charge an invented value. This is the
   fix most likely to move the real-drawing score.
2. **Real drawing conventions in the generator:** ordinate dimensioning, one callout per hole instead of `NX`,
   `∅` and depth symbols, dimensions on jogged leaders, inch alternates in brackets.
3. **More real drawings.** 35 items cannot separate a 1-point change from noise; 150-200 can.
4. Rerun this set after each change, alongside the synthetic `test` and `hard`.
