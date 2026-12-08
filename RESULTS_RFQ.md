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

On parts it has seen, the trained 4B carries over to the new sheet style and the scan noise and is level with or
ahead of the 8B. On flanges it falls behind, and one failure explains most of it: **it leaves the centre bore out of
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

## Next

By the pre-registration, stages 1-2 do not pass their gate yet, because H2 is not shown. The second run adds hole
tables with a single large bore to the training parts (bearing bores in blocks, bored bushings), keeps flanges out of
training, and is registered as a dated addendum to `PREREG_RFQ.md` before it starts. If the flange bore is the
whole story, the flange `extract_holes` score should return to at least the untrained 4B's 68%, and H2 should hold.
