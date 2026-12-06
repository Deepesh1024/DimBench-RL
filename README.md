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

Limits: these are simple synthetic plates, not real engineering drawings, and include no GD&T. One seed is not enough for a claim; repeat with `--seed`.
Training is not RLHF: GRPO here uses a checkable reward, and DPO pairs come from that same check, not from people.
