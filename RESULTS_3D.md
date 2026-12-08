# DimBench-3D Results

Pre-registered evaluation of whether GRPO training on `Qwen/Qwen3-VL-4B-Instruct` (`grpo4b_3d`) beats untrained `Qwen/Qwen3-VL-8B-Instruct` (`base8b`) and untrained `Qwen/Qwen3-VL-4B-Instruct` (`base4b`) on 3D CAD engineering drawings (`test`, `n=500`) and held-out part family/hole geometry (`hard`, `n=500`). See [`PREREG_3D.md`](PREREG_3D.md).

## Pre-Registered Hypothesis Outcomes

Decision rule: paired exact two-sided McNemar `p < 0.05` on the same 500 items per split, using strict accuracy (`<answer>num</answer>` within item `tol`: `0.051` for `volume`, `0.0051` otherwise).

| Hypothesis | Comparison | `grpo4b_3d @ 512` | `grpo4b_3d @ 1024` | Outcome |
|---|---|---|---|---|
| **H1** | `grpo4b_3d > base8b` on `test` | 36.4% vs 23.4% (`p = 3.8e-10`) | 36.4% vs 23.4% (`p = 3.8e-10`) | **Holds** |
| **H2** | `grpo4b_3d > base8b` on `hard` | 38.4% vs 16.8% (`p = 1.7e-21`) | 40.0% vs 16.8% (`p = 2.7e-24`) | **Holds** |
| **H3** | `grpo4b_3d > base4b` on `test` & `hard` | `p = 5.5e-11` (`test`), `3.3e-12` (`hard`) | `p = 9.6e-11` (`test`), `4.5e-13` (`hard`) | **Holds** |

## Setup & Training Notes

- **Leakage check (`dimbench3d.parts._signature`):** `0` overlap between the 4,000 `train` parts and 500 `test` parts, and `0` overlap between `train` and the 500 `hard` parts.
- **vLLM rollout benchmark decision:** Benchmarked `--vllm` colocate (`--vllm-max-len 8192` in `.venv-grpo-vllm`) against plain Transformers rollouts for 5 steps (`prompts=8, gens=8`). Rejected `--vllm` primarily because the off-policy importance-sampling ratio dropped to `0.0014–0.1036` (`~0.001–0.1`, indicating a severe policy/inference mismatch), and also because speed (`79.99 s/step` vs `105.33 s/step` for `bench_hf`, `1.32×`) fell short of the pre-specified `1.5×` threshold (while using `45,109 MiB` vs `43,143 MiB` peak VRAM). Kept plain Transformers rollouts; `PREREG_3D.md` remained unchanged.
- **OOM fallback (recorded change):** Training on `1× NVIDIA L40S` (48 GB) with `PROMPTS=8 GENS=8` hit `torch.OutOfMemoryError` at step 7 (`45.13 GiB` allocated). Cleared `out/grpo4b_3d` and relaunched with `PROMPTS=4 GENS=8` (`micro-batch=8`, `grad_accum=4`) per `PREREG_3D.md`. Across 400 optimizer steps (`2.215e+04` s, `6h 09m`), the model saw **1,600 prompts (`epoch = 0.4`) instead of 3,200**.

## Training Reward Curve

![GRPO 4B Training Reward Curve on DimBench-3D](docs/grpo4b_3d_reward.png)

| Steps | Mean `reward` | `reward_correct` | `reward_format` | Mean Length (tok) | `clipped_ratio` |
|---|---|---|---|---|---|
| 1–50 | 0.209 | 0.179 | 0.030 | 431.0 | 0.699 |
| 51–100 | 0.229 | 0.183 | 0.046 | 381.7 | 0.536 |
| 101–150 | 0.411 | 0.338 | 0.073 | 289.0 | 0.260 |
| 151–200 | 0.445 | 0.366 | 0.079 | 287.8 | 0.208 |
| 201–250 | 0.446 | 0.361 | 0.086 | 255.8 | 0.136 |
| 251–300 | 0.477 | 0.384 | 0.092 | 234.0 | 0.066 |
| 301–350 | 0.508 | 0.414 | 0.094 | 223.2 | 0.055 |
| 351–400 | 0.427 | 0.334 | 0.094 | 227.7 | 0.059 |

- **Reward vs format progression:** Total `reward` rose from `0.209` (steps 1–50) to `0.477–0.508` (steps 251–350, `0.427` in steps 351–400). Reported separately: `reward_correct` climbed from `0.179` (steps 1–50) to `0.384–0.414` (steps 251–350, `0.334` in steps 351–400), while `reward_format` climbed from `0.030` to `0.094` (out of `0.100`).
- **No reward or length collapse:** Only one logged step reached `reward == 0.0000` (step 12, where `mean_len == 512.0` tokens were all truncated). Maximum batch reward was `1.1000` (step 188). The shortest batch mean completion length was `70.12` tokens at step 379 (with high reward `0.8188`); the 7 steps with `mean_len < 100` tokens (steps 283, 300, 306, 309, 339, 379, 387) all had rewards between `0.5063` and `0.8500`.
- **Clipping reduction:** `clipped_ratio` (completions truncated at 512 tokens) fell from `0.699` (`~0.70`) during steps 1–50 to `0.208–0.260` mid-run (steps 101–200) and further to `0.055–0.059` in steps 301–400 as the policy learned concise answers.

## `summarize.py` Results (Strict Accuracy)

### split: `test` (`n = 500`)

| model | tokens | accuracy [95% CI] | answered | hit token limit | mean tokens | count | derived | match | mismatch | volume |
|---|---|---|---|---|---|---|---|---|---|---|
| base2b_tok1024 | 1024 | 7.8% [0.058, 0.105] | 77% | 23% | 577 | 11% | 4% | 23% | 4% | 0% |
| base4b_tok1024 | 1024 | 24.2% [0.207, 0.281] | 43% | 57% | 700 | 92% | 9% | 10% | 8% | 2% |
| base8b_tok1024 | 1024 | 23.4% [0.199, 0.273] | 55% | 45% | 678 | 81% | 11% | 8% | 12% | 4% |
| grpo4b_3d_tok512 | 512 | 36.4% [0.323, 0.407] | 91% | 8% | 245 | 99% | 14% | 31% | 41% | 4% |
| grpo4b_3d_tok1024 | 1024 | 36.4% [0.323, 0.407] | 97% | 2% | 257 | 97% | 12% | 29% | 47% | 4% |

### split: `hard` (`n = 500`)

| model | tokens | accuracy [95% CI] | answered | hit token limit | mean tokens | count | derived | match | mismatch | volume |
|---|---|---|---|---|---|---|---|---|---|---|
| base2b_tok1024 | 1024 | 10.4% [0.08, 0.134] | 69% | 31% | 647 | 16% | 5% | 28% | 2% | 0% |
| base4b_tok1024 | 1024 | 23.6% [0.201, 0.275] | 39% | 60% | 743 | 76% | 13% | 22% | 3% | 0% |
| base8b_tok1024 | 1024 | 16.8% [0.138, 0.203] | 36% | 64% | 801 | 61% | 5% | 14% | 2% | 0% |
| grpo4b_3d_tok512 | 512 | 38.4% [0.342, 0.427] | 87% | 13% | 261 | 89% | 26% | 34% | 36% | 0% |
| grpo4b_3d_tok1024 | 1024 | 40.0% [0.358, 0.444] | 92% | 8% | 307 | 90% | 21% | 32% | 50% | 0% |

## Paired Exact McNemar Tests

| Split | Comparison | Only Baseline Right | Only GRPO Right | Exact McNemar `p` |
|---|---|---|---|---|
| `test` | `base8b_tok1024` vs `grpo4b_3d_tok512` | 23 | 88 | `3.8e-10` |
| `test` | `base8b_tok1024` vs `grpo4b_3d_tok1024` | 23 | 88 | `3.8e-10` |
| `test` | `base4b_tok1024` vs `grpo4b_3d_tok512` | 15 | 76 | `5.5e-11` |
| `test` | `base4b_tok1024` vs `grpo4b_3d_tok1024` | 16 | 77 | `9.6e-11` |
| `test` | `grpo4b_3d_tok512` vs `grpo4b_3d_tok1024` | 16 (512 only) | 16 (1024 only) | `1` |
| `hard` | `base8b_tok1024` vs `grpo4b_3d_tok512` | 17 | 125 | `1.7e-21` |
| `hard` | `base8b_tok1024` vs `grpo4b_3d_tok1024` | 15 | 131 | `2.7e-24` |
| `hard` | `base4b_tok1024` vs `grpo4b_3d_tok512` | 22 | 96 | `3.3e-12` |
| `hard` | `base4b_tok1024` vs `grpo4b_3d_tok1024` | 26 | 108 | `4.5e-13` |
| `hard` | `grpo4b_3d_tok512` vs `grpo4b_3d_tok1024` | 20 (512 only) | 28 (1024 only) | `0.31` |

## Chance Baselines (Most Common Answer per Kind within `tol`)

Computed CPU-only over the 500 ground-truth answers in each split:

| Kind | `test` mode (acc) | `hard` mode (acc) |
|---|---|---|
| `count` | `4.0` — 33/101 (`32.7%`) | `1.0` — 41/104 (`39.4%`) |
| `volume` | `67.4` — 2/115 (`1.7%`) | `200.7` — 2/87 (`2.3%`) |
| `derived` | `3.0` — 9/110 (`8.2%`) | `6.0` — 10/102 (`9.8%`) |
| `match` | `2.0` — 24/86 (`27.9%`) | `1.0` — 31/102 (`30.4%`) |
| `mismatch` | `0.0` — 44/88 (`50.0%`) | `0.0` — 54/105 (`51.4%`) |
| **Combined per-kind mode** | **112/500 (`22.4%`)** | **138/500 (`27.6%`)** |

## Strict vs Lenient Accuracy

`strict` requires `<answer>num</answer>` within `tol`; `lenient` falls back to the last number printed anywhere in the output (`analyze_outputs.py`).

| Model | `test` Strict | `test` Lenient | `test` Answered (`<answer>`) | `hard` Strict | `hard` Lenient | `hard` Answered (`<answer>`) |
|---|---|---|---|---|---|---|
| `base2b_tok1024` | 0.078 | 0.084 | 0.772 | 0.104 | 0.126 | 0.686 |
| `base4b_tok1024` | 0.242 | 0.276 | 0.434 | 0.236 | 0.284 | 0.392 |
| `base8b_tok1024` | 0.234 | 0.268 | 0.550 | 0.168 | 0.212 | 0.362 |
| `grpo4b_3d_tok512` | 0.364 | 0.376 | 0.912 | 0.384 | 0.406 | 0.872 |
| `grpo4b_3d_tok1024` | 0.364 | 0.370 | 0.974 | 0.400 | 0.410 | 0.920 |

## `mismatch` Breakdown (`answer == 0` vs `answer != 0`)

| Split | Model | Overall `mismatch` | `ans == 0` (consistent) | `ans != 0` (mismatched) | Predicted `0` rate |
|---|---|---|---|---|---|
| `test` | `base4b_tok1024` | 7/88 (8.0%) | 2/44 (4.5%) | 5/44 (11.4%) | 3/88 (3.4%) |
| `test` | `base8b_tok1024` | 11/88 (12.5%) | 1/44 (2.3%) | 10/44 (22.7%) | 1/88 (1.1%) |
| `test` | `grpo4b_3d_tok512` | 36/88 (40.9%) | 29/44 (65.9%) | 7/44 (15.9%) | 49/88 (55.7%) |
| `test` | `grpo4b_3d_tok1024` | 41/88 (46.6%) | 31/44 (70.5%) | 10/44 (22.7%) | 54/88 (61.4%) |
| `hard` | `base4b_tok1024` | 3/105 (2.9%) | 1/54 (1.9%) | 2/51 (3.9%) | 1/105 (1.0%) |
| `hard` | `base8b_tok1024` | 2/105 (1.9%) | 1/54 (1.9%) | 1/51 (2.0%) | 1/105 (1.0%) |
| `hard` | `grpo4b_3d_tok512` | 38/105 (36.2%) | 32/54 (59.3%) | 6/51 (11.8%) | 50/105 (47.6%) |
| `hard` | `grpo4b_3d_tok1024` | 52/105 (49.5%) | 39/54 (72.2%) | 13/51 (25.5%) | 60/105 (57.1%) |

## Where the Gain Over the 8B Comes From

Items correct per kind (`grpo4b_3d` at 512 tokens, the pre-registered H1/H2 setting), next to the most-common-answer
baseline. Computed from the `outputs_*.jsonl` files.

| Kind | `test` n | chance | `base8b` | `grpo4b_3d` | gain | `hard` n | chance | `base8b` | `grpo4b_3d` | gain |
|---|---|---|---|---|---|---|---|---|---|---|
| `count` | 101 | 33 | 82 | 100 | +18 | 104 | 41 | 63 | 93 | +30 |
| `derived` | 110 | 9 | 12 | 15 | +3 | 102 | 10 | 5 | 26 | +21 |
| `match` | 86 | 24 | 7 | 27 | +20 | 102 | 31 | 14 | 35 | +21 |
| `mismatch` | 88 | 44 | 11 | 36 | +25 | 105 | 54 | 2 | 38 | +36 |
| `volume` | 115 | 2 | 5 | 4 | −1 | 87 | 2 | 0 | 0 | 0 |
| **total** | 500 | 112 | 117 | 182 | **+65** | 500 | 138 | 84 | 192 | **+108** |

- The untrained 8B scores at the level of the most-common-answer baseline on `test` (117 vs. 112) and below it on
  `hard` (84 vs. 138), mostly because it hits the token limit before answering.
- 45 of the 65 `test` items and 57 of the 108 `hard` items gained over the 8B come from `match` and `mismatch`, where
  `grpo4b_3d` is at chance (`match`) or below it (`mismatch`, by answering "0" often). That part of the margin is
  learning to answer, not learning to read.
- The gains that need the drawing are hole counting (+18 / +30) and derived dimensions on the unseen `stepped`
  family (5 → 26 items, 5% → 25%).
- Fix for the next round: score `mismatch` so that a constant "0" cannot beat chance (for example balanced accuracy
  over consistent and altered items), and check why `match` stays at chance (the four isometric views are small in the
  composite image).

## What the Results Show — and What They Don't

- **All three pre-registered hypotheses hold decisively (`p <= 9.6e-11`):** `grpo4b_3d` beats untrained `base8b` on both `test` (`36.4%` vs `23.4%`) and held-out `hard` (`38.4%`–`40.0%` vs `16.8%`), and beats untrained `base4b` on both splits (`24.2%` `test`, `23.6%` `hard`).
- **True geometric/reasoning gains are concentrated in `count`, `derived` (`hard`), and not wasting tokens:** GRPO drove the `answered` rate from `36%–55%` (`base4b`/`base8b`, hitting the 1024-token limit `45%–64%` of the time) up to `91%–97%` (`test`) and `87%–92%` (`hard`), while cutting mean completion length by ~2.5–3× (`678–801` down to `245–307` tokens).
- **The gain is NOT purely a `<answer>` formatting trick:** Even under `lenient` scoring, `grpo4b_3d` (`37.0%–37.6%` `test`, `40.6%–41.0%` `hard`) still leads `base8b` (`26.8%` `test`, `21.2%` `hard`) and `base4b` (`27.6%` `test`, `28.4%` `hard`) by ~9–20 percentage points.
- **On `mismatch`, the jump from `2%–12%` to `47%–50%` does NOT prove reliable CAD-to-drawing discrepancy detection:** `grpo4b_3d` does not beat the `0.0` majority-class chance baseline (`50.0%` `test`, `51.4%` `hard`). Instead, it learned to output `0` frequently (`56%–61%` on `test`, `48%–57%` on `hard`), raising `ans==0` accuracy to `59%–72%` while `ans!=0` stays at `12%–26%` (matching `base8b`'s `22.7%` on `test`, though higher than `base8b`'s `2.0%` on `hard`).
- **On `match`, performance stays near chance:** `grpo4b_3d` reaches `29%–34%` across splits — well above `base4b`/`base8b` strict (`8%–22%`) only because baselines failed to emit `<answer>` in time, and barely above fixed-choice chance (`27.9%` `test`, `30.4%` `hard`).
- **`volume` remains effectively unsolved (`0%–4%`):** Multi-step 3D solid volume arithmetic (bounding box minus cylindrical/counterbored hole volumes) still fails across all models (chance ~`2%`), showing GRPO on 4B did not unlock multi-feature CSG volume calculation.
- **Doubling the inference budget from `512` to `1024` tokens adds no statistically significant gain (`p = 1.0` `test`, `p = 0.31` `hard`):** Because training capped completions at 512 tokens (where clipping fell to `~6%`), the trained policy finishes within ~250–310 tokens on average.
