---
license: cc-by-4.0
pretty_name: DimBench-RFQ
task_categories:
  - image-text-to-text
  - visual-question-answering
language:
  - en
tags:
  - engineering-drawings
  - manufacturing
  - cad
  - benchmark
  - synthetic
  - ocr
  - document-understanding
  - vlm-benchmark
  - rfq
  - technical-drawings
size_categories:
  - 1K<n<10K
configs:
  - config_name: rfq2
    default: true
    data_files:
      - split: train
        path: rfq2/train-*
      - split: test
        path: rfq2/test-*
      - split: hard
        path: rfq2/hard-*
  - config_name: rfq1
    data_files:
      - split: train
        path: rfq1/train-*
      - split: test
        path: rfq1/test-*
      - split: hard
        path: rfq1/hard-*
---

# DimBench-RFQ: reading machining drawings for quotation

A benchmark for testing whether a vision-language model can extract dimensions, tolerances, hole callouts and
title-block fields from engineering drawings. Results, worked examples and a leaderboard are at
[dimbench-rl.vercel.app](https://dimbench-rl.vercel.app); code is at
[github.com/Deepesh1024/DimBench-RL](https://github.com/Deepesh1024/DimBench-RL); a model trained on it is
[deep1024/DimReader-4B](https://huggingface.co/deep1024/DimReader-4B).

DimBench-RFQ asks a vision-language model to read a 2D machining drawing the way a quotation engineer does.
The questions cover the title block, every printed dimension, every hole and thread callout, the hole table, the
stock envelope and a shaft's turned profile, and each answer is JSON.

Every drawing is generated from a CAD solid (CadQuery / OpenCascade, with hidden-line removal). The answer key
comes from the part's parameters, so it is exact, and there are no annotation errors. Each field of an answer is
scored separately, so a model gets partial credit for what it reads correctly and is charged for anything it
invents.

Code, generator, scorer and results: [github.com/Deepesh1024/DimBench-RL](https://github.com/Deepesh1024/DimBench-RL).
A model trained on the `rfq2` training split:
[deep1024/DimReader-4B](https://huggingface.co/deep1024/DimReader-4B).

A model trained on this benchmark is used in [CADGlance](https://cadglance.vercel.app), an open-source RFQ
workspace that reads the drawing, checks it against the customer's 3D model and maps the quote onto the part.

## Splits and configs

| split | items | parts | sheet style |
|---|---|---|---|
| `train` | 4,000 | milled blocks, turned shafts | ISO-style sheet, first or third angle |
| `test` | 500 | the same families, new parts | the same style |
| `hard` | 500 | blocks, shafts, and **turned flanges, never seen in `train`** | a bilingual German/English DIN-style sheet, printed and scanned |

- **`rfq2`** (default) adds title blocks with empty cells, whose answer is `null`, decoy text near the title block,
  and blocks with a single large bore. Its `read_title` question asks for `null` when a field is missing.
- **`rfq1`** is the first version, without empty cells. It is kept so published run 1 results can be reproduced.

| task (`kind`) | stage | asks for | scorer |
|---|---|---|---|
| `read_title` | 1 | title, drawing number, revision, material, finish, general tolerance, scale, mass, roughness, projection | per field |
| `read_dims` | 1 | every value on a dimension line, exactly as printed | multiset F1 |
| `read_callouts` | 1 | every line of every hole, thread, groove and chamfer callout | multiset F1 |
| `extract_holes` | 2 | the hole table: kind, count, diameter, thread, depth, counterbore, countersink, fit, bolt circle | records matched one to one |
| `extract_envelope` | 2 | prismatic or turned, and the stock size | per field |
| `extract_profile` | 2 | a shaft's diameters, lengths and fits left to right, thread, groove, cross hole | per field |

## Fields

| field | meaning |
|---|---|
| `image` | the drawing, 1400 × 990 px |
| `question` | the exact question asked, ending with "Give only the JSON inside <answer></answer>." |
| `answer` | the answer key, as a JSON string |
| `kind`, `stage`, `scorer` | the task, its stage, and which scorer to use |
| `family` | `block`, `shaft` or `flange` |
| `projection` | `first` or `third` angle |
| `style` | the sheet style |

## Scoring

Use `scoring.py` from the GitHub repository, so your numbers match the published ones:

```python
from datasets import load_dataset
from scoring import item_score          # github.com/Deepesh1024/DimBench-RL

ds = load_dataset("deep1024/dimbench-rfq", "rfq2", split="test")
row = ds[0]
model_output = "<answer>...</answer>"    # your model's reply to row["question"] about row["image"]
print(item_score(model_output, row))     # 0.0 to 1.0
```

Or run the whole benchmark with [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), where it is the
`dimbench_rfq` task (the `rfq2` test and hard splits, with the same scorer):

```bash
python -m lmms_eval --model qwen3_vl --model_args pretrained=Qwen/Qwen3-VL-4B-Instruct --tasks dimbench_rfq --batch_size 1
```

The scorer accepts common spelling variants, such as `Ø40` vs. `40`, `through` vs. `THRU` and `105 mm`. Every
extra field or item counts against the answer. Report the mean over a split, and the score for each `kind`.

## Baselines

Mean partial-credit score, greedy decoding.

| model | `rfq1` test | `rfq1` hard | `rfq2` test | `rfq2` hard |
|---|---|---|---|---|
| Qwen3-VL-2B-Instruct | 38.7% | 19.4% | | |
| Qwen3-VL-4B-Instruct | 79.6% | 64.7% | 78.5% | 62.0% |
| Qwen3-VL-8B-Instruct | 82.0% | 71.8% | 81.9% | 70.6% |
| our first run, trained on `rfq1` | 89.8% | 71.7% | 88.2% | 68.9% |
| [DimReader-4B v1](https://huggingface.co/deep1024/DimReader-4B), trained on `rfq2` | **90.0%** | **72.3%** | 89.2% | 69.7% |
| [DimReader-4B v2](https://huggingface.co/deep1024/DimReader-4B/tree/main/v2), trained on more and harder drawings | | | 94.8% | 82.5% |
| [DimReader-8B v1](https://huggingface.co/deep1024/DimReader-8B/tree/main/v1), trained on the same and on GD&T sheets | | | 94.6% | 89.3% |
| [DimReader-8B v2](https://huggingface.co/deep1024/DimReader-8B), then trained on 129 real drawings too | | | **94.9%** | **89.5%** |

## How close is this to real drawings?

The sheets have the layout of a real drawing: views, hidden lines, dimensions, callouts, a title block. They are
still cleaner and more regular than real ones, and the differences matter. On a small set of real
open-hardware drawings, the main errors came from habits this generator does not produce yet:
- ordinate dimensions;
- one callout per hole instead of `4X`;
- dimensions on jogged leaders;
- inch values in brackets.

There are also no sections, detail views, GD&T frames, sheet metal, assemblies or multi-page sheets. Treat a
high score here as necessary for reading real drawings, not sufficient.

## Contamination

Please do not train on `test` or `hard`. To help keep them out of web-scraped training data, this card carries
the canary string `DIMBENCH-RFQ CANARY 73029d3e-d714-48ca-b508-72f3d619a5fb`.

## Licence

CC BY 4.0. The drawings are generated by the DimBench-RL code and depict no real company's parts.
