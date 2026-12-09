# Round 2: DimBench-RFQ, a staged curriculum from reading a drawing to planning its manufacture

Round 1 (DimBench-3D) rewarded only the final number. The model learned what scores, not how to read: on the
"does the drawing match the STEP file?" task it learned to answer "0" because that was right half the time
(see [`RESULTS_3D.md`](../RESULTS_3D.md#where-the-gain-over-the-8b-comes-from)). Round 2 teaches the skills a
quotation engineer uses, one at a time, with rewards that give credit for each part read correctly.

## What manufacturers actually send

A request for quotation (RFQ) for machined parts usually contains:

| Document | Contents |
|---|---|
| 2D drawing (PDF), the binding document | Orthographic views (first-angle in Europe, ISO 128 / ISO 5456; third-angle in the US, ASME Y14.3), section and detail views, dimensions with tolerances and fits (`Ø20 h6`, `25 ±0.05`), a general tolerance note (`ISO 2768-mK`), GD&T frames, surface roughness (`Ra 1.6`), thread and hole callouts (`4X M8x1.25-6H x 12 DEEP`, counterbores, countersinks), edge notes, and a title block (part number, material such as `EN AW-6082 T6` or `42CrMo4+QT`, finish, heat treatment, mass, scale, revision). Old drawings are often scans with stamps and handwritten changes. |
| 3D model, usually STEP | The geometry. It can disagree with the drawing, which is one of the things a reviewer checks. |
| RFQ text, e-mail or spreadsheet | Quantities, delivery, inspection requirements. |

Part types by process: milled prismatic parts (housings, plates, brackets), turned parts (shafts, pins, bushings,
flanges), then sheet metal, castings and assemblies. Round 2 starts with milled and turned metal parts.

IndustrialMind's quoting workflow (upload, extract material and tolerances, review features and finishes for
manufacturability, BOM and process route, cost estimate, match against existing designs) sets the order of the
stages below.

## Generator

Same principle as DimBench-3D: build the B-rep solid with CadQuery first and derive everything from it.

- **Parts**: milled blocks (plain, tapped, counterbored and countersunk hole patterns, pockets, corner chamfers),
  turned shafts (stepped diameters with fits, grooves, external threads, cross holes, end chamfers); turned flanges
  (bolt circle, bored centre, hub) are held out for the `hard` split.
- **Answer key**: a feature table for every part (type, size, position, depth, thread, fit) and the title-block data.
- **Drawing engine**: first- and third-angle layouts with the ISO projection symbol, dimensions with tolerances and
  fits, hole and thread callouts, cosmetic threads, a title block with material, finish, general tolerance,
  roughness, mass, scale and revision.
- **Hard split**: an unseen part family (flanges), a bilingual German/English (DIN-style) title block that shows the
  projection only as a symbol, and scan noise (skew, blur, JPEG).
- Later: section and detail views, GD&T frames, sheet metal, real CAD from public datasets, injected drawing errors.
- **Real test set**: 50-100 real public drawings labelled by hand. Synthetic scores mean little until this exists.

## Stages

| Stage | Skill | Reward |
|---|---|---|
| 1. Read | title block fields; every printed dimension; every hole and thread callout | per field; multiset F1 over the printed strings |
| 2. Extract | hole table (kind, count, size, thread, depth, counterbore, countersink, fit); turned profile (diameters, lengths, fits, groove, thread, cross hole); stock envelope and part type | per field, records matched one to one |
| 3. Reason | sizes that are not printed, volume and mass, 2D to 3D matching | exact number |
| 4. Check | drawing vs. STEP and internal consistency: which feature is wrong and how | balanced over consistent and faulty items, so "nothing is wrong" cannot win |
| 5. Plan | process (turn, mill, both), risks (tight fits, deep small holes, thin walls), missing inputs | checklist F1 against a rule engine |
| 6. Route | operation sequence and cycle time from a transparent time model | within tolerance of the model |
| 7. Real world | scanned, mixed-standard drawings | the hand-labelled set |

## The loop for every stage

1. Generate `train`, `test` and `hard` (unseen family and style). Pre-register hypotheses and the decision rule.
2. Measure the current model before training.
3. If it scores near zero, warm up with a small supervised set of worked answers: GRPO cannot learn from all-zero rewards.
4. GRPO with the partial-credit reward.
5. Break the errors down by feature type, view, tolerance type and style; generate more of what fails; fix any
   scoring shortcut the policy finds.
6. Gate: the stage passes only if it reaches its target on `test` and `hard` and earlier stages drop by no more than
   2 points. Each stage's training mix keeps 20-30% of earlier stages' data.

## Growing one model instead of switching

Each stage starts from the previous stage's merged weights. Capacity grows in this order:

1. Image resolution and tiling. Drawings carry small text; this adds no parameters.
2. A LoRA per stage, merged after the stage passes its gate.
3. Sparse upcycling (Komatsuzaki et al., 2022): copy the feed-forward blocks of the upper layers into experts with a
   router, keep the learned weights, continue training. Trigger rule, decided before it is needed: upcycle when a new
   stage makes earlier stages drop by more than 2 points despite replay, or when a stage's held-out score plateaus
   while training reward still has headroom. On one 48 GB GPU this may need LoRA on the experts or upcycling only
   some layers.

## Status

- [x] Stage 1-2 generator: milled blocks and turned shafts (train/test), flanges and DIN-style sheets (hard)
- [x] Partial-credit scorers and `--gen rfq` in `eval_vllm.py`, `evaluate.py` and `grpo.py`; `run_rfq.sh`
- [x] Baselines (Qwen3-VL 2B / 4B / 8B), pre-registration, first stage 1-2 GRPO run ([`RESULTS_RFQ.md`](../RESULTS_RFQ.md)): beats the 8B on `test`, ties it on `hard`
- [x] Second run: `null` title fields and large block bores. `null` works on real drawings; the flange bore is not fixed ([`RESULTS_RFQ.md`](../RESULTS_RFQ.md#run-2-9-dec-2026))
- [ ] Stage 1-2 gate (H2): round bored parts in training, or an explicit centre-bore instruction
- [x] First real-drawing test set: 10 open-hardware drawings, 35 questions ([`RESULTS_REAL.md`](../RESULTS_REAL.md))
- [x] Train `null` for fields missing from the sheet (run 2: 4 of 53 invented, from 32)
- [ ] Real drawing conventions in the generator; a fresh set of 150-200 real questions labelled before any model sees them
