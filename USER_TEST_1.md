# User test 1: a SolidWorks engineer tries the model on his own drawings

The first test by someone outside the project, on drawings the model has never seen and of a part type it was
never trained on. 12 December 2026, run live on a call.

## The tester

**Shresth Chaudhary**, robotics engineer and SolidWorks-certified designer. His team from SRM's robotics lab,
one of the oldest robotics labs in India, finished in the national top 5 at Robocon India 2026.

## Setup

- The public [Colab demo](https://colab.research.google.com/github/Deepesh1024/DimBench-RL/blob/main/demo.ipynb)
  on a free T4 GPU, with the released model
  [`deep1024/dimbench-rfq-qwen3-vl-4b-grpo`](https://huggingface.co/deep1024/dimbench-rfq-qwen3-vl-4b-grpo).
- His own part: a sheet-metal enclosure with bent flanges and square cut-outs, drawn in SolidWorks.
  **The model was trained only on milled blocks and turned shafts**, so this is out of its training range.
- The images were screen captures from SolidWorks, not exported sheets: about 850 to 1,200 px wide, thin grey
  dimension text on a beige background, and in the second one the title block cropped off. The model was trained
  on sheets about 1,400 px wide with black text on white.

| sheet 1: full sheet, no dimensions | sheet 2: dimensioned views, title block cropped off |
|---|---|
| ![sheet 1](docs/assets/user_test_1/sheet1_full_no_dims.png) | ![sheet 2](docs/assets/user_test_1/sheet2_dimensioned.png) |

Sheet 1 had nine views and an almost empty title block (only the drawing number was filled in) and no dimensions,
so it could only test whether the model admits there is nothing to read. Sheet 2 shows the same part with
dimensions and callouts added, and the results below use it.

## Results on sheet 2

**Dimensions** (every value printed on a dimension line): 11 of 14 right.

| | values |
|---|---|
| read correctly | 110.00, 5.00, 16.50, 5.00, 24.00, 55.00, 35.00, 155.00, 129.83, 2.47, 3.00 |
| misread | `84.88` (printed 84.83), `0.33` (printed 0.25) |
| missed | the second `2.47` |
| wrong | `Ø3.00`: the hole is Ø2.00, and a hole callout does not belong in this list |

**Hole and thread callouts** (text on leader arrows): 1 of 2 right. The answer should be
`["TRUE R1.00", "Ø2.00"]`. The model returned `TRUE R1.00` correctly, read `Ø2.00` as `Ø3.00` again, and added
four dimension values (`0.33`, `2.47`, `2.47`, `3.00`). Those four come from the isometric view, where SolidWorks
draws dimensions with slanted lines that look like leader arrows. The model has only seen flat 2D views.

**Shaft profile** (turned parts only): correct. The part is not a shaft, and the model returned no segments and
`null` for thread, groove and cross hole instead of inventing a shaft.

Not scored: **Holes**, because the sheet never states a hole count, so it has no single right answer;
**Title block**, because the block was cropped off sheet 2.

**Reading of the results.** On a part type it never trained on, from low-contrast screen captures, the model read
most printed values correctly and declined to invent a shaft that was not there. Its two clear failures were
small digits (`Ø2.00` → `Ø3.00` and `0.25` → `0.33`, the same misreads in both questions, which points at image
quality) and telling dimensions from callouts on an isometric view. Neither has been retested on a full-resolution
export yet. The second failure is the same one that leads the errors on the real-drawing set 2, where every model
lists plain dimensions as callouts ([`RESULTS_REAL.md`](RESULTS_REAL.md)).

## Shresth's feedback

- He appreciated the model.
- **"Let the pipeline take CAD files; it will get a lot better."** A STEP file gives the exact geometry (outer
  size, every hole diameter and position) with nothing to misread. The drawing is still needed for what a STEP
  file usually does not carry: tolerances, thread specs, material, finish and notes.
- He first expected to enter the material himself, as in a quoting form. The model reads the material from the
  title block, and the demo did not say so.

## What we are changing

1. **Exact text from the PDF, or OCR for scans.** Drawings exported from CAD as PDF store their text as text,
   so every string and its position can be pulled out with no reading errors. Giving those strings to the model
   with the image targets the `Ø2.00` → `Ø3.00` kind of failure directly. Scans and screenshots fall back to OCR.
2. **CAD input, as Shresth suggested.** Take a STEP file next to the drawing: geometry from the CAD model,
   requirements from the drawing, and anything where the two disagree flagged for a person.
3. **A clearer demo.** One line in the app saying that the model reads everything, the material included, from
   the drawing itself.
4. **A retest** of sheet 2 exported from SolidWorks as a full-resolution PNG (File → Save As), to separate image
   quality from what the model cannot read yet.

The test also found two install bugs in the Colab notebook, fixed the same evening (`8315294`, `d841590`). His
run was the first time the notebook ran end to end on a real GPU.
