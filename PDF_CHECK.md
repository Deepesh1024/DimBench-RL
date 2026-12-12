# Checking answers against the PDF's text

[CADGlance](https://github.com/Deepesh1024/cad-glance) reads a drawing with the model, then checks every printed
string the model returns (dimensions, callouts, title-block fields) against the text stored in the PDF: confirmed,
corrected to the sheet's string, or flagged for a person. This page measures whether that check raises accuracy.

**Method.** No new model runs: `python -m pdf_check` takes the replies three models already gave on the two real
drawing sets ([`RESULTS_REAL.md`](RESULTS_REAL.md)), applies the check, and scores the answers with and without it
against the same answer keys. The third column also sets title-block values that are not on the sheet to null.
`pdf_check/ingest.py` and `pdf_check/snap.py` are copies of CADGlance's.

## Result: no real gain on clean CAD PDFs

Mean partial-credit score over all questions:

| model | set 1 (35 questions): alone → checked → + null | set 2 (113 questions): alone → checked → + null |
|---|---|---|
| trained 4B | 87.7% → 87.7% → 88.2% | 66.7% → 66.7% → 66.7% |
| untrained 4B | 81.7% → 81.7% → 82.9% | 60.7% → 60.7% → 60.7% |
| untrained 8B | 80.9% → 80.9% → 81.3% | 60.4% → 60.5% → 60.6% |

- **The models almost never misread a printed string in a clean PDF,** so there is almost nothing to correct
  (set 1, trained 4B: 121 of 127 checked strings are on the sheet). Their errors are choosing the wrong strings
  (plain dimensions listed as callouts), leaving some out, and filling title fields that are blank. A check against
  the sheet's text can't fix those.
- **Setting unfound title values to null** helps a little on set 1 (+0.4 to +1.2 points) and not on set 2.
- **Set 2 coverage is partial.** 17 of its 34 PDFs could not be fetched automatically (moved files, a Zenodo record
  page, a dataset behind a login), and 6 of the fetched ones store their text as drawn shapes, which the check
  detects and skips. Only 12 of its checkable answers per model were checked, so set 2 says little either way.
- **The first version of the rules made scores worse.** It "corrected" `3 x Ø 4.30 THRU ALL` to `4.30 THRU ALL`,
  because these PDFs leave the hole count and the Ø out of their text. Corrections now only swap characters, and a
  missing count, Ø or ± is not held against a value.

## What follows

The check is a safety net: it shows which values come straight off the sheet and which need a person. It is not a
score booster on PDFs. Misread digits do happen on screenshots and scans (the user test's `Ø2.00` read as `Ø3.00`
was on a screenshot, [`USER_TEST_1.md`](USER_TEST_1.md)), where OCR plus this check is the next step. On PDFs the
larger gains are elsewhere: telling callouts from dimensions, and giving the PDF text to the model with the image.

```bash
python -m pdf_check --set oshw --outputs results_real2/outputs_grpo4b_rfq2_tok512_oshw.jsonl
```
