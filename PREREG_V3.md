# DimBench-RFQ run 3 (generator v3): pre-registration

Written on 20 Dec 2026, before any model, trained or untrained, has been run on a v3 sheet.

## Why

On real set 2 the whole gain of runs 1 and 2 was in hole tables; `read_callouts` stayed near 50% for every model
(RESULTS_REAL.md). On the synthetic `test` split the untrained 4B already scores 94% on `read_callouts`, so GRPO had
almost nothing to learn from there. Both runs also used 400 steps of 4 prompts, 1,600 of the 4,000 training items.

## What changes

1. **Data.** `dimbench_rfq/v3.py`, 4,000 `train` and 500 `test` items in `outrfq3/`. Its docstring lists the conventions.
   Task mix: callouts 3, title, holes and envelope 2 each, dimensions and profile 1 each.
2. **Length.** 1,000 steps instead of 400. The step-400 checkpoint is evaluated as well: step 400 against run 2 shows
   the change of data, the final step against step 400 shows the extra training.

Everything else is as in run 2: `Qwen/Qwen3-VL-4B-Instruct`, LoRA r = 16, 4 prompts x 8 generations, 512 tokens, the same
reward, seed 0. `check_v3.py` found no item, out of 400, whose answer is missing from its sheet.

**The real sets are not clean tests of run 3.** The v3 conventions were chosen from the errors on real set 2 and by
looking at the sheets and keys of both real sets. Results on them are development results and will be labelled so. A claim
about unseen real drawings needs a third set, labelled before run 3 sees it.

## Predictions

Test: `compare.py`, paired two-sided sign-flip on mean partial credit; holds if p < 0.05 in the stated direction.

- **T1:** run 3 (final) beats run 2 on `outrfq3/test`.
- **T2:** run 3 (final) beats the untrained 8B on `outrfq3/test`.
- **T3 (guard):** run 3 is no more than 2 points below run 2 (89.2%) on `outrfq2/test`.
- **T4 (guard):** run 3 is no more than 2 points below run 2 (69.7%) on `outrfq2/hard`. Its sheet layout and flange
  family are still unseen, but v3 trains on scan noise, so `hard` is no longer a test of unseen noise.
- **D1 (development):** on real set 2, corrected labels, run 3 beats run 2 (66.7%), with `read_callouts` above run 2's 50.5%.
- **D2 (development):** on real set 1, run 3 is no more than 3 points below run 2 (87.7%).
- **C1 (confirmatory, when the set exists):** run 3 beats run 2 and the untrained 8B on a third real set.

Reported whatever the outcome: per-task scores, exact match, callout strings listed per sheet against the key, projection
answered `null` where none is shown and where one is, and any task more than 2 points below run 2.

## Hardware note (22 Dec 2026, before any run 3 training)

Run 3 will run on an RTX 4090 (24 GB) instead of a 48 GB GPU. The settings above do not change. Generating a step's 32
answers in one call is estimated to need about 23 GiB, so training uses `--gen-chunk 16` (then 8 if needed): the 32 answers
are generated in smaller groups with the same weights and joined before rewards, advantages and the loss are computed.
Only the order in which random numbers are drawn differs. If the training pass itself runs out of memory, `--accum 8`
halves the per-device batch; TRL's `dapo` loss still divides by the tokens of the whole step.

Checked on a Kaggle T4 with TRL 1.19.0 before any training: with the same fixed answers (Qwen3-VL-2B, 2 prompts × 4
answers), every micro-batch loss is identical with and without `--gen-chunk`, and the gradients differ by 0.14%, the same
as between two runs without it. TRL's own `generation_batch_size` (`--gen-batch`), the fallback named in an earlier
version of this note, changes the loss (-0.3009 instead of -0.3045) and is not used.

The setting actually used, its peak memory and its time per step from `run_v3.sh trial` will be added here before the
full run starts. The evaluations use `--gpu-util 0.92`, which only changes how many requests vLLM runs at once.
