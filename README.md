# DimBench-RL: teaching a small vision-language model to read engineering drawings

Machine shops get requests for quotation as PDF drawings. Someone has to read each one: the part's size, every
hole, the tolerances, the material and the finish. This project asks whether a small open model (Qwen3-VL, 2B to
8B parameters) can learn to do that reading through reinforcement learning, using drawings that are generated
with exactly known answers so every answer can be checked automatically.

The method stays the same throughout. A generator builds a part, draws it and writes the answer key. The model
answers questions about the drawing, and a scorer checks each answer. GRPO then trains on that score. Every
synthetic result is measured on 500 drawings the model never saw. Most experiments also have a `hard` split in a drawing
style or part family that never appears in training. For the main experiments the hypotheses were written down
before training ([`PREREG_3D.md`](PREREG_3D.md), [`PREREG_RFQ.md`](PREREG_RFQ.md)).

![Sample drawings from the current generator: milled block, turned shaft, and the hard split's unseen flange and scanned DIN sheet](docs/samples_rfq.png)

## What we found

1. **On the kind of drawing it trained on, a trained 4B beats an untrained 8B.** This held in every round: by
   10 points on 2D plates, and by 8 points on quotation drawings with partial credit (90.0% vs. 82.0%, p = 1e-05).
   The trained model also writes shorter answers.

2. **The gain shrinks on anything training left out.** On a new sheet style the untrained 8B catches up (quotation
   drawings, 72.3% vs. 71.8%) or stays ahead (2D plates, by 7 points). On a part family the model never saw (turned
   flanges), it leaves the large centre bore out of the hole table, because no training part had one. Adding
   large bores to rectangular blocks did not fix this.

3. **The model learns whatever the reward pays for, including shortcuts.** With a reward for the final number
   only, it learned a spacing rule that is right only for 3-hole plates. On a "does this drawing match the CAD
   file?" task it learned to answer "no difference", which was right half the time. For that reason the current
   benchmark scores every field separately, charges every invented field and holds out whole part families.

4. **On real drawings, the first problem was not reading but inventing.** On 10 real machining drawings from
   open-hardware projects, all models filled empty title-block fields (finish, revision, tolerance) with nearby text.
   For a quotation, inventing a value is worse than leaving it blank. Training on blank fields and decoy text cut
   invented values from 32 of 53 to 4. It also put the trained 4B ahead of the untrained 4B on the real set
   (87.7% vs. 81.7%, p = 0.008). Simply asking for `null` did most of the work for every model, though.

5. **It runs cheaply.** Served with vLLM on one L40S, the 2B model keeps its offline accuracy. At 16 parallel
   requests it handles 16 drawings a second with 95% of answers back within 1.4 s.

## Results at a glance

| benchmark | metric | trained 4B | untrained 4B | untrained 8B | details |
|---|---|---|---|---|---|
| 2D plates v2, training style / unseen style | exact answers | **81.6%** / 51.6% | 70.0% / 45.2% | 71.4% / **59.0%** | [round 1](docs/ROUND1.md#v2-harder-drawings-qwen3-vl-4b-and-8b-one-l40s-dec-2026) |
| 3D CAD parts, test / unseen part family | exact answers | **36.4%** / **38.4%** | 24.2% / 23.6% | 23.4% / 16.8% | [`RESULTS_3D.md`](RESULTS_3D.md) |
| quotation drawings, test / hard | partial credit | **90.0%** / **72.3%** | 79.6% / 64.7% | 82.0% / 71.8% | [`RESULTS_RFQ.md`](RESULTS_RFQ.md) |
| real drawings, 35 questions | partial credit | **87.7%** | 81.7% | 80.9% | [`RESULTS_REAL.md`](RESULTS_REAL.md) |

Read the 3D row with care. Always giving each task's most common answer scores 22.4% / 27.6% there, so the
untrained 8B is at chance level. Much of the trained model's lead comes from the two matching tasks, where it is
itself at or below chance. The real-drawing row comes from the same 12 sheets on which the blank-field problem was found,
so it is not yet a clean test. Each row is one training run with one seed.

## What's next

- **A larger real test set, labelled before any model sees it.** It should have 150-200 questions. 35 questions
  cannot separate a few points from noise, and these 35 have now been used to design a fix.
- **Real drawing habits in the generator:** ordinate dimensions, one callout per hole instead of `4X`, depth
  symbols, and dimensions on jogged leaders. These caused the callout and hole-table errors on the real set.
- **The flange gap:** round bored parts in training, or a question that asks for the centre bore outright.
- **Later stages of the quoting workflow,** after reading: checking a drawing against its CAD file, choosing the
  process and its risks, then sequencing operations and estimating cycle time ([`docs/ROADMAP_R2.md`](docs/ROADMAP_R2.md)).

## The work in order

| round | what changed | write-up |
|---|---|---|
| v1 | 2D plates and Qwen3-VL-2B; GRPO beat DPO, but two-thirds of the gain was the model learning to answer within its token budget | [`docs/ROUND1.md`](docs/ROUND1.md#v1-one-plate-style-qwen3-vl-2b) |
| v2 | harder plates with GD&T and scanned sheets; 4B and 8B | [`docs/ROUND1.md`](docs/ROUND1.md#v2-harder-drawings-qwen3-vl-4b-and-8b-one-l40s-dec-2026) |
| serving | the v1 model behind a vLLM endpoint, with throughput, latency and per-request logging | [`docs/ROUND1.md`](docs/ROUND1.md#serving-the-grpo-model-vllm-034-one-l40s-dec-2026) |
| 3D | parts built as CAD solids, so the drawing, the 3D views and the STEP file always agree | [`RESULTS_3D.md`](RESULTS_3D.md), [`docs/ROUND1.md`](docs/ROUND1.md#dimbench-3d-drawings-isometric-views-and-step-files-from-real-cad-solids) |
| RFQ | quotation drawings (blocks, shafts, flanges), JSON answers with partial credit | [`RESULTS_RFQ.md`](RESULTS_RFQ.md), [`docs/DIMBENCH_RFQ.md`](docs/DIMBENCH_RFQ.md) |
| real | 10 real open-hardware drawings, then a second run that trains `null` for blank fields | [`RESULTS_REAL.md`](RESULTS_REAL.md) |

## Running it

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
bash run_rfq.sh data        # 4000 train / 500 test / 500 hard drawings in outrfq/ (needs CadQuery)
bash run_rfq.sh baselines   # untrained Qwen3-VL 2B / 4B / 8B -> results_rfq/summary.md
MODEL=Qwen/Qwen3-VL-4B-Instruct NAME=grpo4b_rfq bash run_rfq.sh grpo
```

Earlier rounds use `run_l40.sh` (v1), `run_v2.sh` (v2) and `run_3d.sh` (3D); see [`docs/ROUND1.md`](docs/ROUND1.md).
Everything was run on one NVIDIA L40S (48 GB). A 4B GRPO run of 400 steps takes about 4 hours. Every model answer
is saved next to its score in `results_*/outputs_*.jsonl`, so any number here can be checked against what the
model actually wrote.
