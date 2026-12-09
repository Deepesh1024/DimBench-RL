# DimBench-RL: post-training a small VLM to read dimensioned drawings

Synthetic plate drawings with exactly known answers; GRPO (verifiable reward) and DPO (preference pairs) compared
with the untrained model on 500 unseen drawings in the training style (`test`) and 500 in an unseen style (`hard`).

![Sample drawings: training style vs unseen hard style](docs/samples.png)

The `hard` style uses limit tolerances (`DIA 13.2 / 12.8` instead of `±`), smaller text, distractor notes and 3–6 holes.
Regenerate with `python make_samples.py`.

## Results (one seed, NVIDIA L40S, Dec 2026)

Qwen3-VL-2B-Instruct, LoRA r=16 on the language model's attention. 500 drawings per split, greedy decoding, 256 new tokens.
Accuracy means the number inside `<answer></answer>` is within 0.005 mm of the truth. Brackets are 95% Wilson intervals.

| Model (256-token budget unless stated) | `test` (training style) | `hard` (unseen style) | Gave a parseable answer (test / hard) | Train time |
|---|---|---|---|---|
| base | 65.4% [61.1, 69.4] | 32.8% [28.8, 37.0] | 73.8% / 44.8% | - |
| base, 1024-token budget | 74.6% [70.6, 78.2] | 51.0% [46.6, 55.4] | 90.2% / 77.2% | - |
| GRPO (400 steps) | **79.8%** [76.1, 83.1] | **66.2%** [61.9, 70.2] | 100% / 99.2% | 2 h 16 m |
| DPO (1,061 pairs) | 74.4% [70.4, 78.0] | 58.4% [54.0, 62.6] | 94.8% / 93.2% | 9 m (+33 m pair sampling) |

Per question type, `test` / `hard` (from `results_l40s/analysis.md`):

| Question | What it needs | base | base, 1024 tokens | GRPO | DPO |
|---|---|---|---|---|---|
| width, thickness, count | read one value or count | 85–100% / 56–96% | 86–100% / 68–96% | 100% / 92–100% | 100% / 78–100% |
| hole max / min | apply a ± or limit tolerance | 72–79% / 4–7% | 99–100% / 54–61% | **100% / 83–92%** | 100% / 71–83% |
| pitch, first-to-last hole | `TYP` spacing × (holes − 1) | 6% / 1% | 18% / 6% | 45% / 20% | 9% / 4% |
| edge to nearest hole point | edge-to-centre − radius | 2% / 0% | **10%** / 0% | 0% / 0% | 2% / 0% |

Paired exact McNemar tests on the same 500 items: GRPO vs base, 73 items only GRPO got right vs 1 only base got right on `test`
(169 vs 2 on `hard`), p < 1e-20. GRPO vs DPO: 30 vs 3 on `test`, 49 vs 10 on `hard`, p < 1e-5.
**GRPO vs base with a 1024-token budget: 34 vs 8 on `test` (p = 7e-5), 92 vs 16 on `hard` (p = 4e-14).**
DPO vs base with 1024 tokens: 16 vs 17 on `test` (p = 1), 70 vs 33 on `hard` (p = 3e-4).

What this does and does not show:
- **About two-thirds of GRPO's `test` gain is the token budget.** Lenient parsing barely helps the base model (+3 / +6 points),
  because its failures are reasoning cut off at 256 tokens, not missing tags. Given 1024 tokens, the base model rises to
  74.6% / 51.0%. GRPO, using only 256 tokens, is still significantly ahead on paired items: +5 points on `test` (p = 7e-5) and
  **+15 points on the unseen `hard` style** (p = 4e-14). Even with 1024 tokens, most unanswered base outputs are
  repetition loops (median ≈ 4,000 characters), so more budget alone does not fix them. Most of what GRPO learned is to reason briefly and commit
  to an answer. The rest is reading the unseen tolerance notation (hole limits on `hard`: 54–61% → 83–92%).
- **Real gain on single-step reading in the unseen style.** On `hard`, tolerance questions reach 83–92%, in a notation
  (`DIA 20.15 / 19.85`) never seen in training, against 54–61% for the base model even with 4× the tokens.
- **No real gain on two-step geometry.** GRPO answers `edge` with the printed edge-to-centre value and never subtracts the radius.
  Its `pitch` gain is a shortcut: it computes width − (holes − 1) × edge distance, which equals the right answer only for
  3-hole plates. It is correct on 22/31 and 15/19 three-hole plates, and 1 of 81 plates with 4–6 holes. On 2-hole plates it is
  right only when it repeats the printed spacing. An outcome-only reward pays for a rule that is right on a subset, and
  GRPO found one. When no sample is ever right (`edge`), it gets no signal at all. Training also cost something here: with 1024 tokens
  the base model gets 10% of `edge` questions right on `test`, and GRPO gets none.
- **GRPO beat DPO** on this seed, significantly on paired items. On `test`, DPO with 256 tokens only matches the base model given 1024
  (74.4% vs 74.6%, p = 1); on `hard` it is ahead (58.4% vs 51.0%, p = 3e-4). DPO pairs come from base-model samples, so DPO cannot learn what the base model never produced.
- One seed only, synthetic plates, no GD&T. Not a claim about real engineering drawings.

## v2: harder drawings, Qwen3-VL 4B and 8B (one L40S, Dec 2026)

![Generator v2 samples: training style (top) and unseen hard style (bottom)](docs/samples_v2.png)

Generator v2 ([`drawings2.py`](drawings2.py); regenerate the sheet with `python make_samples.py --v2`) adds a side view, a 1–3 row
hole grid placed off-centre, an optional large bore, fillets, a GD&T position frame with datums, and a title block with a
general-tolerance table. There are 12 question types in four groups:
- read: width, height, position tolerance
- count: number of holes
- tolerance: hole max / min, thickness max from the side view, and width max from the general-tolerance table
- geometry: span, edge to hole, right margin, and a diagonal by Pythagoras

`hard` (bottom row) uses conventions never seen in training: ordinate dimensions, limit tolerances (`Ø10.25 / 9.75`), up to 3×6 holes,
a revision table, more notes, and a scanned look (slight rotation, blur, noise, JPEG, tinted paper).

The GRPO setup is the same as v1, applied to Qwen3-VL-4B-Instruct (LoRA r=16, correctness + format reward): 350 steps × 8 prompts × 8 samples
with 512 new tokens, taking 7 h 34 m on one L40S. Evaluation uses vLLM ([`eval_vllm.py`](eval_vllm.py)) with greedy decoding on 500 drawings per split.
Full tables are in [`results_v2/summary.md`](results_v2/summary.md) and every output is in `results_v2/outputs_*.jsonl`.

| Model | Token budget | `test` (training style) | `hard` (unseen style) |
|---|---|---|---|
| Qwen3-VL-2B, untrained | 1024 | 47.8% [43.5, 52.2] | 23.0% [19.5, 26.9] |
| 2B GRPO from v1 (above) | 256 | 50.4% [46.0, 54.8] | 27.0% [23.3, 31.1] |
| Qwen3-VL-4B, untrained | 1024 | 70.0% [65.8, 73.9] | 45.2% [40.9, 49.6] |
| Qwen3-VL-8B, untrained | 1024 | 71.4% [67.3, 75.2] | **59.0%** [54.6, 63.2] |
| **4B GRPO on v2** | 512 | **81.6%** [78.0, 84.8] | 51.6% [47.2, 56.0] |
| 4B GRPO on v2 | 1024 | 82.4% [78.8, 85.5] | 51.6% [47.2, 56.0] |

Paired exact McNemar tests on the same 500 items. Each cell gives items only the first model got right vs items only the second got right, and the p-value.

| Comparison | `test` | `hard` |
|---|---|---|
| 4B GRPO (512) vs 4B untrained (1024) | 82 vs 24, p = 1e-8 | 59 vs 27, p = 7e-4 |
| 4B GRPO (512) vs 8B untrained (1024) | 81 vs 30, p = 1e-6 | 49 vs 86, p = 0.002 (8B better) |
| 8B vs 4B, both untrained (1024) | 67 vs 60, p = 0.59 | 107 vs 38, p = 9e-9 |
| 4B GRPO, 1024 vs 512 tokens | 4 vs 0, p = 0.13 | 20 vs 20, p = 1 |

Per question type, `test` / `hard`, all at 1024 tokens:

| Question | 4B untrained | 8B untrained | 4B GRPO |
|---|---|---|---|
| width, height, thickness max, hole min/max (`test`) | 98–100% | 80–100% | 98–100% |
| position tolerance (GD&T frame) | 34% / 15% | 45% / **100%** | **83%** / 46% |
| edge to nearest hole point | 38% / 0% | 70% / 2% | **83%** / 0% |
| span (first to last hole) | 49% / 33% | 40% / **67%** | **65%** / 55% |
| right margin | 51% / 67% | 57% / 67% | **71%** / **78%** |
| width max (general-tolerance table) | 31% / 5% | 41% / 14% | **47%** / **26%** |
| diagonal (Pythagoras) | 6% / 3% | 6% / 9% | 23% / 9% |
| hole max / min on `hard` (limit tolerance) | 43% / 49% | **52%** / **60%** | 34% / 45% |
| count on `hard` | **68%** | 62% | 62% |

The 4B GRPO model was trained only on v2 and never saw v1, so v1 is a check of whether it transfers to a different layout
(`results_v1_bigger/`, 1024 tokens):

| Model | v1 `test` | v1 `hard` |
|---|---|---|
| 4B untrained | 80.4% | 68.4% |
| 8B untrained | 89.4% | 76.2% |
| 4B GRPO on v2 | 86.4% | 74.2% |

On v1, 4B GRPO vs untrained 4B is 47 vs 17 (p = 2e-4) on `test` and 44 vs 15 (p = 2e-4) on `hard`. Against 8B it is 28 vs 43 (p = 0.10)
and 33 vs 43 (p = 0.30), not a significant difference.

What this does and does not show:
- **In the training style, RL beats twice the parameters.** The trained 4B is 10 points ahead of the untrained 8B (p = 1e-6) while
  generating fewer tokens (174 vs 283 on average). Scale alone buys nothing there: untrained 8B and 4B tie on `test` (p = 0.59).
- **GRPO amplifies what the base model can already sometimes do.** `edge` goes from 38% to 83% because the untrained 4B was right often
  enough to produce reward signal. In v1 the untrained 2B got `edge` right 2% of the time at the 256-token budget it trained with, and
  GRPO ended at 0%. `diag` (6% for the untrained 4B) only reaches 23%.
- **What it learned transfers to a different generator.** On v1, which it never trained on, the 4B GRPO model is 6 points above its base
  on both splits and statistically tied with the 8B.
- **Scale wins on the unseen style.** On `hard` the untrained 8B leads the trained 4B by 7 points (p = 0.002), and the RL gain over the
  4B base shrinks from +12 to +6 (p = 7e-4). Three failure modes stand out:
  - Limit tolerances: the trained model reads `Ø11.1 / 10.9` as a nominal 11.1, adds ±0.1 from the general-tolerance table, and
    answers 11.2. Hole max on `hard` falls below the base model (43% → 34%).
  - Ordinate dimensions: it takes a coordinate as a distance, so `diag` on `hard` is 0% at 512 tokens and 9% at 1024.
  - No nominal size on the sheet: `edge` needs the hole radius, and `hard` prints only limits (`Ø13.25 / 12.75`), so the nominal
    13 has to be taken as their midpoint. No model does this (0–2% for all three); they use 13.25, ignore the radius, or misread the limits.
- **The `hard` gap is not truncation.** With 1024 instead of 512 tokens the trained model changes 20 answers to right and 20 to wrong (p = 1).
- **`hard` was fixed after the first release** (old numbers are in commit `bf71bf1`). Its questions named holes by nominal size
  ("the 12 mm holes") while the sheet prints only limits. That cut both ways: the 8B often answered 0 to "how many 12 mm holes" (22% on
  `count`), and `edge` questions handed every model the diameter (8B 58%). Questions now say "pattern holes", and the scan noise is
  now seeded so `hard` images are identical on every run. Answers, `train` and `test` are unchanged. All `hard` numbers above are from
  the fixed split: `count` for the 8B rose to 62%, `edge` fell to 0–2% for every model, and the overall ranking did not change.
- Next steps this points to:
  - Randomise drawing conventions (± vs limit tolerances, chain vs ordinate dimensions) during training, and hold out a third style for testing.
  - Run GRPO on the 8B, which needs smaller micro-batches: the 4B run peaked at 35 GB of 48 GB.
- One seed and one training run. Synthetic rectangular plates only, with no sections or threads.

Reproduce:

    SIZES="2B 4B 8B" bash run_v2.sh baselines
    MODEL=Qwen/Qwen3-VL-4B-Instruct NAME=grpo4b_v2 STEPS=350 MAXNEW=512 bash run_v2.sh grpo

## Serving the GRPO model (vLLM 0.34, one L40S, Dec 2026)

The adapter is merged into the base weights and served with vLLM behind an OpenAI-style API on localhost. Full numbers are in
[`results_serving/summary.md`](results_serving/summary.md). Reproduce with `bash serve/run_serving.sh`; it stops the server when done.

**Same accuracy through the server.** All 1,000 evaluation drawings were sent through the endpoint: 80.0% on `test` and 66.8% on `hard`,
against 79.8% / 66.2% offline. Each item was scored correct or wrong the same way in 98.6% / 95.8% of cases, and the remaining
flips go both ways (McNemar p = 1.0 / 0.66). Only about 35% of outputs are word-for-word identical: vLLM's kernels round differently
from the offline transformers code, so greedy decoding drifts in wording but reaches the same answer. Parity has to be checked on the
answers, not the text.

**Throughput and latency** (fresh drawings at every level, about 352 prompt tokens and 104 output tokens per request):

| Concurrent requests | Drawings/s | Drawings/hour | p50 latency | p95 latency | GPU cost per 1,000 drawings at $1/h |
|---|---|---|---|---|---|
| 1 | 1.8 | 6,455 | 0.53 s | 0.97 s | $0.155 |
| 16 | 16.1 | 57,889 | 0.83 s | 1.39 s | $0.017 |
| 64 | 33.5 | 120,536 | 1.68 s | 3.37 s | $0.008 |
| 128 | 37.4 | 134,559 | 2.89 s | 6.01 s | $0.007 |

- Batching gives 21× the single-stream throughput. Past 64 concurrent requests it adds 12% throughput but nearly doubles p95 latency,
  so 16 (p95 under 2 s) or 64 (p95 under 5 s) are the sensible operating points.
- Time to first token is 47 ms for a single request; nearly all the latency is generating about 100 tokens of reasoning.
- Accuracy in the load test falls from 75% to 69% at high concurrency, but those levels happened to draw more `edge` and `pitch`
  questions (33% against 22%). Using the offline accuracy for each question type and split, observed accuracy is within 1 standard error of the
  expected value at every level except concurrency 32 (−2.3). There is no clear sign that load changes answers, though a 1–2 point effect is not ruled out.
- `$1/h` is a placeholder GPU price, so scale the cost column linearly. The 41.5 GB of GPU memory is vLLM's pre-allocated cache, not what
  the 2B model needs. The client ran on the same machine, so there is no network time.
- These drawings are small (640×480). Real drawing scans are much larger and will make the image-encoding step a far bigger share of latency.

Every request is logged to a `requests` table (Postgres or SQLite; see [`serve/reqlog.py`](serve/reqlog.py) and
[`serve/queries.sql`](serve/queries.sql)) with the output, parsed answer, correctness, latency and token counts, so
unanswered outputs, slow requests and failures by question type can be queried after the fact.

    python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
    bash run_l40.sh baseline
    bash run_l40.sh grpo
    bash run_l40.sh dpo

Results are appended to `results.jsonl` with 95% intervals; every model answer is kept in `outputs_*.jsonl`.

Limits: these are synthetic plates, not real engineering drawings. v1 has no GD&T; v2 has only a position frame and datums.
One seed is not enough for a claim; repeat with `--seed`.
Training is not RLHF: GRPO here uses a checkable reward, and DPO pairs come from that same check, not from people.

## DimBench-3D: drawings, isometric views and STEP files from real CAD solids

Full evaluation results and analysis are in [`RESULTS_3D.md`](RESULTS_3D.md) (pre-registration: [`PREREG_3D.md`](PREREG_3D.md)). All three pre-registered hypotheses **hold** (paired exact McNemar `p < 0.05` on 500 items per split): `grpo4b_3d` beats untrained `Qwen3-VL-8B` on `test` (**H1**, `p = 3.8e-10`) and held-out `hard` (**H2**, `p = 1.7e-21` / `2.7e-24`), and beats untrained `Qwen3-VL-4B` on both splits (**H3**, `p <= 9.6e-11`). Training used `PROMPTS=4 GENS=8` (reduced from `8×8` after step-7 OOM; see [`docs/grpo4b_3d_reward.png`](docs/grpo4b_3d_reward.png)).

| model | tokens | test acc [95% CI] | hard acc [95% CI] | test (count / derived / match / mismatch / vol) | hard (count / derived / match / mismatch / vol) |
|---|---|---|---|---|---|
| chance (mode/kind) | — | 22.4% | 27.6% | 33% / 8% / 28% / 50% / 2% | 39% / 10% / 30% / 51% / 2% |
| base2b_tok1024 | 1024 | 7.8% [0.058, 0.105] | 10.4% [0.08, 0.134] | 11% / 4% / 23% / 4% / 0% | 16% / 5% / 28% / 2% / 0% |
| base4b_tok1024 | 1024 | 24.2% [0.207, 0.281] | 23.6% [0.201, 0.275] | 92% / 9% / 10% / 8% / 2% | 76% / 13% / 22% / 3% / 0% |
| base8b_tok1024 | 1024 | 23.4% [0.199, 0.273] | 16.8% [0.138, 0.203] | 81% / 11% / 8% / 12% / 4% | 61% / 5% / 14% / 2% / 0% |
| grpo4b_3d_tok512 | 512 | 36.4% [0.323, 0.407] | 38.4% [0.342, 0.427] | 99% / 14% / 31% / 41% / 4% | 89% / 26% / 34% / 36% / 0% |
| grpo4b_3d_tok1024 | 1024 | 36.4% [0.323, 0.407] | 40.0% [0.358, 0.444] | 97% / 12% / 29% / 47% / 4% | 90% / 21% / 32% / 50% / 0% |

**Read the headline with care.** The untrained 8B is no better than always giving each task's most common answer
(23.4% vs. 22.4% on `test`): it mostly runs out of tokens before answering. Of GRPO's +65 items over the 8B on `test`
(+108 on `hard`), +45 (+57) come from `match` and `mismatch`, where the trained model is at chance (`match`) or below
it (`mismatch`, where it learned that "0" is often right). The real reading gains are hole counting (+18 / +30 items)
and derived dimensions on the unseen part family (5% → 25%). Matching 3D views and computing volume remain unsolved,
and `mismatch` needs a scoring change so that answering "0" cannot win. Details in [`RESULTS_3D.md`](RESULTS_3D.md#where-the-gain-over-the-8b-comes-from).

![DimBench-3D samples: plate, L-bracket and the held-out stepped block (top); the match task (bottom)](docs/samples_3d.png)

v1 and v2 draw 2D plates directly. DimBench-3D builds every part as a B-rep solid with CadQuery (OpenCascade)
and derives everything from that solid, so the 2D drawing, the 3D views and the STEP file always agree:

- **Parts**: rectangular plates with through or blind hole grids and an optional pocket, and L-brackets with holes
  in the base and the flange (`train`/`test`); a stepped block with counterbored holes is held out for `hard`.
  Each solid's volume from the CAD kernel is checked against its closed-form volume, so a generator bug fails loudly.
- **Views**: front, top and right views in third-angle projection, and isometric views, all from OpenCascade's
  hidden-line removal (hidden edges dashed). Dimensions and hole callouts (`THRU`, `x 8 DEEP`, `CBORE`) are drawn
  from the part's parameters.
- **STEP**: each mismatch item's part is exported to STEP, read back, and summarised face by face (cylinders with axis,
  centre, diameter and extent; planar faces with normal and extent). The summary uses only the STEP file.

| Task | Input | Needs |
|---|---|---|
| `count` | drawing | every hole in every view, including flange holes seen only in the front view |
| `volume` | drawing | every size and callout, cm³ to 0.1 |
| `derived` | drawing | a size that is never printed, e.g. material left under a blind hole |
| `match` | drawing + four isometric views | 2D-to-3D: rule out mirrored, moved and re-counted hole layouts |
| `mismatch` | drawing + STEP summary | give the printed value that disagrees with the CAD model, or 0 if none does (half the items are consistent) |

![Shaded renders of one part per family](docs/parts_3d.png)

```bash
bash run_3d.sh data        # CadQuery venv, then 4000 train / 500 test / 500 hard items in out3d/
bash run_3d.sh smoke       # 20 items through vLLM and 2 GRPO steps: checks the pipeline end to end
bash run_3d.sh baselines   # untrained Qwen3-VL 2B / 4B / 8B, 1024 tokens -> results_3d/summary.md
MODEL=Qwen/Qwen3-VL-4B-Instruct NAME=grpo4b_3d bash run_3d.sh grpo
```

The GPU machine only needs the generated `out3d/` folder: `dimbench3d/disk.py` loads items from it, so the
training and vLLM venvs do not need CadQuery. `--gen 3d` works in `eval_vllm.py`, `evaluate.py` and `grpo.py`.

Each item is one PNG plus a JSONL record (`question`, `answer`, `kind`, `tol`, `family`, and the STEP path for
mismatch items). Answers are numbers, so `scoring.py` applies; `volume` items carry `tol` 0.051 for rounding.
Still synthetic: prismatic parts only, no threads, sections, fillets or GD&T yet, and the isometric views in the match task are line drawings (`views.shaded` renders shaded ones).

## Round 2, DimBench-RFQ: reading a drawing the way a quotation engineer does (in progress)

Round 1 rewarded only a final number, and the model learned shortcuts. Round 2 is a staged curriculum that follows
the quoting workflow (read, extract, reason, check, plan, route), with partial credit for every field read
correctly. The plan, including when the model is grown instead of replaced, is in
[`docs/ROADMAP_R2.md`](docs/ROADMAP_R2.md). Stages 1 (read) and 2 (extract) are built and trained once.

**First result** ([`RESULTS_RFQ.md`](RESULTS_RFQ.md), pre-registered in [`PREREG_RFQ.md`](PREREG_RFQ.md)): GRPO on
Qwen3-VL-4B raises its mean score from 79.6% to 89.8% on `test` and beats the untrained 8B there (82.0%,
p = 1e-05). On `hard` it ties the 8B (71.7% vs. 71.8%, not shown). Split by part family, the 4B is ahead on blocks
(+10 points), level on shafts and behind on the unseen flanges (−5), mostly because it leaves a flange's centre bore
out of the hole table: the training parts never list a single large bore. The second run adds such bores to the
training parts, with flanges still held out.

**First real-drawing test** ([`RESULTS_REAL.md`](RESULTS_REAL.md)): 35 questions on 10 real machining drawings from
open-hardware projects. The GRPO 4B scores 75.6%, the untrained 4B 74.5% and the untrained 8B 67.5%: the synthetic
training gain mostly does not carry over yet. The main real-world failure is shared by all three models: they fill
title-block fields that are empty on the sheet (finish, revision, tolerance) with nearby text instead of answering
`null`, because every synthetic sheet had every field filled.

**Run 2: training `null`** ([`RESULTS_REAL.md`](RESULTS_REAL.md#run-2-training-null-9-dec-2026)). Run 2 adds
synthetic title blocks with empty cells and decoy text, and asks for `null` when a field is missing. With that
question, the trained 4B scores 87.7% on the real set, against 81.7% for the untrained 4B (p = 0.0081) and 80.9% for
the untrained 8B. It invents 4 of 53 missing title fields, against 32 before. Most of that drop comes from simply
asking for `null`: the untrained models fall to 8-12 with the new question alone. Training takes it the rest of the
way. Run 2 keeps run 1's synthetic score (90.0% on `test`). It does not fix the flange bore (60% vs. the 68%
target), and the real set is the one the fix was designed on, so a fresh real set is the next test.

![DimBench-RFQ samples: milled block, turned shaft, and the hard split's unseen flange and scanned DIN sheet](docs/samples_rfq.png)

- **Parts** (`dimbench_rfq/parts.py`): milled blocks with plain, tapped (`M8x1.25-6H`), counterbored and countersunk
  hole patterns, pockets and corner chamfers; turned shafts with stepped diameters and fits (`Ø25 h6`), grooves,
  external threads, cross holes and end chamfers. Turned flanges with a bolt circle and a bored centre appear only
  in `hard`.
- **Sheets** (`dimbench_rfq/sheet.py`): first- or third-angle layouts with the ISO projection symbol, hidden lines
  from OpenCascade, tolerances and fits, hole and thread callouts, cosmetic threads, and a title block with material,
  finish, general tolerance (ISO 2768), scale and mass (from the CAD volume and the material's density). `hard` uses
  a bilingual German/English DIN-style sheet that shows the projection only as a symbol, printed and scanned.
- **Answers are JSON and scored with partial credit** (`scoring.py`): per field for the title block, envelope and
  turned profile; one-to-one matched records for the hole table; multiset F1 for "copy every dimension" and "copy
  every callout". Spelling variants (`Ø40` vs. `40`, `through` vs. `THRU`, `105 mm`) are accepted; every extra
  predicted field counts against.

| Task | Stage | Asks for |
|---|---|---|
| `read_title` | 1 | title, drawing number, revision, material, finish, general tolerance, scale, mass, roughness, projection |
| `read_dims` | 1 | every value on a dimension line, exactly as printed |
| `read_callouts` | 1 | every line of every hole, thread, groove and chamfer callout |
| `extract_holes` | 2 | the hole table: kind, count, diameter, thread, depth, counterbore, countersink, fit, bolt circle |
| `extract_envelope` | 2 | prismatic or turned, and the stock size |
| `extract_profile` | 2 | a shaft's diameters, lengths and fits left to right, thread, groove and cross hole |

```bash
bash run_rfq.sh data        # 4000 train / 500 test / 500 hard items in outrfq/
bash run_rfq.sh smoke       # 20 items through vLLM and 2 GRPO steps
bash run_rfq.sh baselines   # untrained Qwen3-VL 2B / 4B / 8B -> results_rfq/summary.md (exact and mean score)
MODEL=Qwen/Qwen3-VL-4B-Instruct NAME=grpo4b_rfq bash run_rfq.sh grpo
```

Still synthetic and still missing: section and detail views, GD&T frames, sheet metal, and the real-drawing test
set that will say whether any of this transfers.
