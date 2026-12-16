# Checking answers against the PDF's text

[CADGlance](https://github.com/Deepesh1024/cad-glance) reads a drawing with the model, then checks every printed
string the model returns (dimensions, callouts, title-block fields) against the text stored in the PDF: confirmed,
corrected to the sheet's string, or flagged for a person. This page measures whether that check raises accuracy.

**Method.** No new model runs: `python -m pdf_check` takes the replies three models already gave on the two real
drawing sets ([`RESULTS_REAL.md`](RESULTS_REAL.md)), applies the check, and scores the answers with and without it
against the same answer keys. The third column also sets title-block values that are not on the sheet to null.
`pdf_check/ingest.py` and `pdf_check/snap.py` are copies of CADGlance's.

## Result: half a point at most on clean CAD PDFs

Mean partial-credit score over all questions:

| model | set 1 (35 questions): alone → checked → + null | set 2 (113 questions): alone → checked → + null |
|---|---|---|
| trained 4B | 87.7% → 87.7% → 88.2% | 66.7% → 67.2% → 67.1% |
| untrained 4B | 81.7% → 81.7% → 82.9% | 60.7% → 61.2% → 61.7% |
| untrained 8B | 80.9% → 80.9% → 81.3% | 60.4% → 60.8% → 60.0% |

**Correction, 17 Dec 2026.** The first version of this page gave set 2 as unchanged (66.7% → 66.7% for the trained
4B). That run had usable PDFs for only 6 of the 34 sheets: the rest were missing, and four files were GitHub web
pages saved with a `.pdf` name, which were counted as PDFs without text. The set 2 column now uses all 34 PDFs. The
tool now tests every file before using it and prints how many sheets it could check, and 10 source links that had a
wrong file name are fixed. Set 1 was not affected.

- **Few strings need correcting.** On set 1, 121 of the trained 4B's 127 checked strings are on the sheet. On set 2
  the check corrected 4 of its 362, all Chinese callouts written with traditional characters where the sheet has
  simplified ones. That accounts for the whole gain. The larger errors are choosing the wrong strings (plain
  dimensions listed as callouts), leaving some out, and filling title fields that are blank. A check against the
  sheet's text can't fix those.
- **It flags a misreading it does not correct.** Two set 2 sheets print tolerances without a leading zero, and the
  trained 4B dropped the decimal point in 10 of them: `3.5±.1` became `3.5±1`, ten times too loose. The untrained 4B
  did the same 9 times, the 8B never. The check marks these as not found on the sheet, so a person has to catch them.
- **Many flags are false alarms.** On set 2, 98 of the trained 4B's 362 strings were not found. In 80 of those every
  number is on the sheet; 37 are inch values such as `[0.250]` whose brackets are missing from the PDF's text.
- **Setting unfound title values to null** adds 0.4 to 1.2 points on set 1. On set 2 it adds 0.5 for the untrained 4B
  and takes away 0.1 (trained 4B) and 0.8 (8B), because some correct values are not found either.
- **Coverage.** 32 of the 34 set 2 PDFs have text to check. The other two store it as drawn shapes and are skipped.
- **The first version of the rules made scores worse.** It "corrected" `3 x Ø 4.30 THRU ALL` to `4.30 THRU ALL`,
  because these PDFs leave the hole count and the Ø out of their text. Corrections now only swap characters, and a
  missing count, Ø or ± is not held against a value.

## What follows

The check is a safety net: it shows which values come straight off the sheet and which need a person. It is not a
score booster on PDFs. Misread digits also happen on screenshots and scans (the user test's `Ø2.00` read as `Ø3.00`
was on a screenshot, [`USER_TEST_1.md`](USER_TEST_1.md)), where OCR plus this check is the next step. On PDFs the
larger gains are elsewhere: telling callouts from dimensions, and giving the PDF text to the model with the image.

```bash
python -m pdf_check --set oshw --outputs results_real2/outputs_grpo4b_rfq2_tok512_oshw.jsonl
python -m pdf_check --set oshw2 --outputs results_oshw2/outputs_grpo4b_rfq2_tok512_oshw2.jsonl
```

The drawings are not in this repository. For set 2, save each PDF in `real/oshw2/pdf/` under its sheet's name, from the
links in [`real/oshw2/labels.json`](real/oshw2/labels.json). The tool downloads the 20 with a direct link itself; the
other 14 are on Zenodo and Mendeley Data and have to be saved by hand.
