# DimBench-3D Pre-Registration

Registered before any DimBench-3D GPU run (`base` commit `abed751`).

## Hypotheses

- **H1:** GRPO-trained `Qwen/Qwen3-VL-4B-Instruct` (`grpo4b_3d`) beats untrained `Qwen/Qwen3-VL-8B-Instruct` (`base8b`) on `test`.
- **H2:** GRPO-trained `Qwen/Qwen3-VL-4B-Instruct` (`grpo4b_3d`) beats untrained `Qwen/Qwen3-VL-8B-Instruct` (`base8b`) on `hard` (unseen `stepped` block family and counterbored hole type).
- **H3:** GRPO-trained `Qwen/Qwen3-VL-4B-Instruct` (`grpo4b_3d`) beats untrained `Qwen/Qwen3-VL-4B-Instruct` (`base4b`) on both `test` and `hard`.

## Protocol & Metric

- **Metric:** Strict accuracy — a numeric value inside `<answer></answer>` within the item's tolerance `tol` (`0.051` for `volume` items rounded to `0.1` cm³, `0.0051` for all other items).
- **Evaluation:** 500 items per split (`test`, `hard`), greedy decoding (`temperature=0.0`), via `eval_vllm.py --gen 3d`.
- **Token budgets:** Baselines (`base2b`, `base4b`, `base8b`) are evaluated at `1024` max new tokens. `grpo4b_3d` is evaluated at `512` (its training completion budget) and at `1024`.
- **Training:** `MODEL=Qwen/Qwen3-VL-4B-Instruct NAME=grpo4b_3d bash run_3d.sh grpo` (400 steps, 8 prompts × 8 generations, `max-new=512`; if OOM occurs, reduce to `PROMPTS=4 GENS=8` and record the change).

## Decision Rule

- A hypothesis holds **only if** the paired exact two-sided McNemar test on the same 500 items gives **p < 0.05** in the hypothesized direction (with `grpo4b_3d` strictly outperforming the comparator).
- Otherwise, report the hypothesis as **not shown**, whichever way the point estimate leans.
