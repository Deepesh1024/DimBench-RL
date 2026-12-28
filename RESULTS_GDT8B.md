# The 8B trained on GD&T (dRL run 8): result of the registered test

28 Dec 2026. Plan: [`PREREG_GDT.md`](https://github.com/Deepesh1024/DimBench-RL/blob/main/PREREG_GDT.md), addendum of 14 Dec and its three technical notes. Model: [deep1024/dimbench-gdt-qwen3-vl-8b-lora](https://huggingface.co/deep1024/dimbench-gdt-qwen3-vl-8b-lora).

**T1 holds.** On the 25 NIST test sheets with OCR and tiles, the trained 8B scores **79.1%** against **55.3%** for the untrained 8B:
+23.8 points, paired sign-flip p = 0.0002, 22 sheets better, 1 worse, 2 equal. This is the only decisive test, and it was fixed before training.

| test | untrained 8B | trained 8B | sheets |
|---|---|---|---|
| **NIST test sheets, OCR + tiles (T1, committed untrained answers)** | **55.3%** | **79.1%** | 25 |
| the same, untrained 8B scored again on the A100 | 57.5% | 79.1% (p = 0.0003) | 25 |
| NIST test sheets, picture only | 27.4% | 73.6% | 25 |
| generated test sheets, OCR + tiles | 46.4% | 90.5% | 200 |

The untrained 8B differed by 2.2 points between the two machines, more than the 2 points allowed, so both comparisons are given, as planned.

## Frame lines

179 frame lines on the 25 sheets; a missing line counts as wrong.

| | type | zone | tolerance | modifiers | datums | whole line right |
|---|---|---|---|---|---|---|
| untrained 8B | 43% | 54% | 65% | 53% | 55% | **19%** |
| trained 8B, OCR + tiles | 71% | 79% | 81% | 77% | 78% | **55%** |
| trained 8B, picture only | 63% | 77% | 77% | 72% | 74% | 44% |

## What SFT and RL each add

| test | untrained | SFT | SFT + RL | RL against SFT |
|---|---|---|---|---|
| NIST test sheets, OCR + tiles | 55.3% | 74.4% (p = 0.011) | 79.1% | +4.7, p = 0.094: not clear |
| NIST test sheets, picture only | 27.4% | 57.8% | 73.6% | +15.8, p = 0.004 |
| generated test sheets, OCR + tiles | 46.4% | 88.6% | 90.5% | +1.8, p = 0.005 |
| frame lines completely right (NIST, OCR + tiles) | 19% | 48% | 55% | |

Most of the gain comes from SFT. Much of what RL adds is fewer endless answers: with the picture only, 7 of 25 answers ran into the token limit
after SFT and 2 after RL. In the main test, 3.2 of the 4.7 points come from one such sheet (ftc-09_p4, 0% to 80%).

## Checks

- Not only unreadable answers: on the 20 sheets where every model gave a readable answer, 66.5% -> 83.7%.
- Every one of the 8 test parts gains (+9 to +45 points). Tested over parts instead of sheets: p = 0.008.
- No test sheet's answer occurs in training. 118 of the 179 lines have a frame that occurs nowhere in training: whole line right 21 -> 66.
- All answers scored again on the Mac with the repo's code: no difference.

## Limits

- Only 3 of 25 sheets are completely right, and 45% of the frame lines still have a mistake.
- On one sheet (ftc-10_p3) the trained model repeats itself until the token limit and scores 0; the untrained model had 52% there.
- Frame types that the 5 real training sheets don't show: type right on 23% -> 41% of only 22 lines.
- 25 sheets of 8 parts, all in NIST's own drawing template: official test drawings, not drawings from a workshop. One training run, one seed.
- The OCR + tiles condition was chosen after seeing the untrained 8B's scores (written in the plan before training).
