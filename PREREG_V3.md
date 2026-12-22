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

## Hardware note 2 (22 Dec 2026, before any run 3 training)

The 4090 cannot be reached for now, so run 3 trains on Kaggle's two T4s (16 GB each) with `kaggle/run3.sh`, in sessions of
about 11 hours that end with a checkpoint and continue from it. What differs from the plan above:

- **Precision: fp16 instead of bf16**, which the T4 lacks. This is a real difference from run 2, so a small gap between
  the two runs cannot be put down to the data alone.
- **Two GPUs.** Each generates and trains on 16 of the step's 32 answers, 8 at a time (`--gen-chunk 8`), 4 per
  micro-batch. With the same fixed answers (Qwen3-VL-2B, 2 prompts × 4 answers), one and two GPUs give the same loss
  (-0.304492) and gradients that differ by 0.3%; two runs on one GPU differ by 0.14%.
- **Checkpoints** every 50 steps; the ones evaluated are still step 400 and the final step.
- **Measured in the trial** (32 stand-in sheets, 3 steps): about 122 s per step, so about 34 hours for 1,000 steps, and
  a 12.3 GiB peak. With every answer at the full 512 tokens it is 12.1 GiB for training and 11.7 GiB in a run with full
  generation. Stopping on the time limit and resuming in a second session worked.

The 4,000 training sheets are the original files, checked by hash: redrawn on Linux they would lose the Mac fonts. Data,
order seed, steps, reward, loss, learning rate and evaluation plan are unchanged. All models compared in one test are
evaluated on the same kind of GPU in the same precision.
