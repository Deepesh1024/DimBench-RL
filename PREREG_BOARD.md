# Version 2 on the official DimBench-RFQ test: rules fixed before the run

Written 29 Dec 2026, about 16:10 IST, before version 2 answered any official question.

- **Questions:** the 1,000 official ones, `rfq2` `test` (500) and `hard` (500), from the public dataset, unchanged. One picture per question, the whole sheet, greedy, up to 1,024 tokens
  (the limit the untrained models had; version 1 had 512 and was cut off on 0 to 0.2%).
- **Models:** version 1 (the main folder of deep1024/DimReader-4B) and version 2 (run 10's two parts on top of it, the same files as in `v2/`). Version 1 is asked again to see that this machine gives the
  old score (89.2 and 69.7, +/- 0.5); its row on the board is not changed.
- **Score:** `scoring.py`, unchanged, on the Mac.
- **B1.** Version 2 goes on the board with both scores, whichever way they go. If it is below version 1 on `test` or `hard`, the model page says so too.
- **B2.** "Better than version 1" or "better than the untrained 8B" is only said for a split where the paired sign-flip test over its 500 questions gives p < 0.05.
- Asked once. Nothing about version 2 is changed after seeing the result.

**Checked before:** none of version 2's training sheets has a seed of the official sets (31 to 33 million). 70 of the 500 `test` answers and 49 of the 500 `hard` answers also occur as an answer in its training
sets, all of them short hole, callout or stock-size answers (version 1's training set: 96 and 63). No title block, size list or shaft profile is the same. The flange family and the bilingual DIN sheet were not drawn
for training, so `hard` is still unseen in that sense, but version 2 has practised on scans and on many more sheet styles than version 1.

## Result, 29 Dec 2026, 21:18 IST (scored once)

| | test | fully right | hard | fully right |
|---|---|---|---|---|
| **version 2** | **94.8%** | 73.2% | **82.5%** | 42.2% |
| version 1, asked again on the same card | 89.0% | 52.2% | 70.1% | 18.2% |
| version 1, on the board | 89.2% | 52.2% | 69.7% | 18.0% |
| Qwen3-VL-8B, on the board | 81.9% | 36.8% | 70.6% | 17.6% |
| Qwen3-VL-4B, on the board | 78.5% | 30.2% | 62.0% | 10.8% |

- The check holds: version 1 asked again is 0.2 below and 0.4 above its board scores, inside the 0.5 allowed.
- **B2: better than version 1 on both** (+5.8 and +12.4, p < 0.0001 each, against version 1 asked again) **and better than Qwen3-VL-8B on both** (+12.8 and +11.8, p < 0.0001 each).
- Largest gains on `hard`: hole tables 68.7 to 96.2, shaft profiles 64.7 to 83.9. No gain on `hard` stock sizes: 49.0 to 49.3, the weakest question.
- **B1:** version 2 is on the board with both scores.
