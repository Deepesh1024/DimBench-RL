---
license: apache-2.0
base_model: Qwen/Qwen3-VL-4B-Instruct
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- vision-language-model
- engineering-drawings
- manufacturing
- grpo
- reinforcement-learning
- qwen3-vl
- cad
- ocr
- document-understanding
- information-extraction
- rfq
- title-block
- technical-drawings
datasets:
- deep1024/dimbench-rfq
language:
- en
---


[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Deepesh1024/DimBench-RL/blob/main/demo.ipynb)

Try it on your own drawing in a Colab notebook on a free T4 GPU, or see examples at
[dimbench-rl.vercel.app](https://dimbench-rl.vercel.app). To use it on a whole RFQ, open
[CADGlance](https://cadglance.vercel.app): it reads the drawing with this model, checks it against the customer's 3D
model and maps the quote onto the part ([source](https://github.com/Deepesh1024/cad-glance)).

# DimReader-4B

Based on [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct). Until 29 December 2026 this model was called `dimbench-rfq-qwen3-vl-4b-grpo`. Old links and code still work.

It reads machining drawings the way a quotation engineer does. Given a
drawing, it returns the title block, printed dimensions, hole and thread callouts, the hole table, the stock
envelope or a shaft's turned profile, as JSON. When a title-block field is not on the drawing, it answers `null`
instead of making one up.

Use it to pull quoting data out of drawing images: part number, material, finish, tolerances, hole and thread
callouts and stock size, as JSON you can feed into a quoting sheet or ERP. It is a small model (4B) for milled
blocks and turned shafts, so check its limits below before using it on other parts.

[github.com/Deepesh1024/DimBench-RL](https://github.com/Deepesh1024/DimBench-RL). The benchmark is the
[deep1024/dimbench-rfq](https://huggingface.co/datasets/deep1024/dimbench-rfq) dataset, and you can score any model
on it with [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval): `--tasks dimbench_rfq`.

## Two versions

| | 30 new real drawings | DimBench-RFQ `test` | DimBench-RFQ `hard` | where it is |
|---|---|---|---|---|
| **v2** (29 December 2026) | **82.2%** | **94.8%** | **82.5%** | folder [`v2/`](https://huggingface.co/deep1024/DimReader-4B/tree/main/v2), added on top of v1 |
| v1 (9 December 2026) | 58.3% | 89.2% | 69.7% | the main folder, unchanged |

For comparison, Qwen3-VL-8B, twice the size, scores 81.9% on `test` and 70.6% on `hard`.

Use v2 for real drawings. The main folder stays v1, because
[DimReader-CAD-4B](https://huggingface.co/deep1024/DimReader-CAD-4B) and other code are built on those weights.

## v2

```bash
pip install torch torchvision transformers accelerate peft pillow
hf download deep1024/DimReader-4B v2/read_drawing.py --local-dir .
python v2/read_drawing.py drawing.png title     # or: callouts, dims, holes, envelope, profile
```

The script loads v1, adds the two parts of v2 and shows the model five pictures: the whole sheet and its
four quarters. Small print is much easier to read that way, and the main test below was asked like this. To load the
model in your own code:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

repo = "deep1024/DimReader-4B"
model = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto")
for part in ("v2/part1", "v2/part2"):  # in this order
    model = PeftModel.from_pretrained(model, repo, subfolder=part).merge_and_unload()
processor = AutoProcessor.from_pretrained(repo)
```

### Results of v2

The main test is 30 real drawings from 12 makers. Neither version had seen them, and the rules for judging the result
were written down before the training. Both versions got the same pictures and the same 94 questions.

| test | questions | v1 | v2 |
|---|---|---|---|
| **30 new real drawings, with quarters** | 94 | 58.3% | **82.2%** |
| 20 real LIGO drawings, with quarters | 40 | 63.4% | **84.0%** |
| 20 real LIGO drawings, whole sheet only | 40 | 54.1% | **69.0%** |
| real drawings, set 1 (whole sheet) | 35 | 87.0% | 87.7% |
| real drawings, set 2 (whole sheet) | 113 | 66.6% | **71.9%** |
| newer, more varied synthetic drawings (whole sheet) | 500 | 70.8% | **88.1%** |

- On the 30 new drawings the gain is 23.8 points (95% range 18.1 to 29.8, p < 0.0001). v2 is better on 28 of
  them and worse on 1.
- It answers 52 of the 94 questions fully right (v1: 14). On 6 of the 30 drawings every answer is right
  (v1: none).
- In the first row, empty title-block fields earn nothing. The other rows use the benchmark's own score. Answers could
  be 2,048 tokens long here, so v1's numbers differ a little from the older table below.
- The 30 drawings and their answers are not public.

### What v2 still gets wrong

- **24 of the 30 drawings have at least one wrong answer.** Check everything before you quote or make a part.
- **Counting holes** over several views is weak: 46% on 5 questions.
- **Tolerance frames** came up in only 4 questions, so this test says little about them. For those, use
  [DimReader-GDT-8B](https://huggingface.co/deep1024/DimReader-GDT-8B).
- On real set 1 it is about the same as v1.
- One training run, one seed. The answer key was written, then read a second time, by one reader who is not a machinist.
- The [demo](https://huggingface.co/spaces/deep1024/dimbench-rl-demo) opens with v2. Its second tab and CADGlance still use v1.

### How v2 was trained

1. **Learning from answers.** 7,987 synthetic sheets in nine steps, from single callouts to whole sheets with sections,
   detail views, tolerance frames, revision tables and parts lists. Shown in mixed order, 998 updates of 8 sheets,
   learning rate 5e-5. This part brought the gain: after it, the model already scored 83.1% on the 30 drawings.
2. **Reinforcement learning (GRPO).** 400 steps of 4 questions with 8 answers each on 1,600 other synthetic sheets,
   learning rate 1e-5. An empty field earns no reward here. It added about 1 point on the quoting questions and nothing
   on the 30 drawings.

Both parts are LoRA adapters (r = 16, alpha 32) on the language model's attention projections, trained on one shared
A100. No real drawing was used in training. Some training sheets show parts from the
[FreeCAD library](https://github.com/FreeCAD/FreeCAD-library) (CC BY 3.0).

---

Everything below is about **v1**.

## Results of v1

Mean partial-credit score (every field scored separately; invented fields count against). The two Qwen columns are the models as
Qwen released them; this model was trained from Qwen3-VL-4B.

| evaluation | this model | Qwen3-VL-4B | Qwen3-VL-8B |
|---|---|---|---|
| synthetic RFQ drawings, `test` (500) | **90.0%** | 79.6% | 82.0% |
| synthetic RFQ drawings, `hard`: unseen sheet style and part family (500) | **72.3%** | 64.7% | 71.8% |
| real drawings, set 1 (35 questions, 10 drawings) | **87.7%** | 81.7% | 80.9% |
| real drawings, set 2: new and harder (113 questions, 34 drawings) | **63.9%** | 57.9% | 57.5% |

Set 2 is the fairer test. Set 1's errors were used to design this model's training data; set 2 was labelled, and its
tests registered, before any model saw it. Its drawings are also harder, so every model scores lower there.

- Against Qwen3-VL-8B on `test`: +8.1 points, paired sign-flip p = 1e-05. On `hard` there is no clear
  difference (+0.5 points, 90% range -1.3 to +2.3, p = 0.62).
- Against Qwen3-VL-4B on real set 1: +6.0 points, p = 0.0081.
- On real set 2: +6.4 points against Qwen3-VL-8B (p = 0.019) and +6.0 against Qwen3-VL-4B (p = 0.0002).
  Almost all of that gain is in hole tables (68% vs. 36% and 41%). Callouts stay around 50% for every model.
- On real set 1 it fills in 4 of 53 title-block fields that are empty on the sheet. Qwen3-VL-4B
  fills in 12 with the same question, and 33 when the question does not ask for `null`.

## Use v1

The model was trained on one image and one question per turn, with the question phrased exactly as below. Answers
come back inside `<answer></answer>`.

```python
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

repo = "deep1024/DimReader-4B"
model = AutoModelForImageTextToText.from_pretrained(repo, dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained(repo)

question = (
    "This is a manufacturing drawing from a request for quotation. "
    'Read the title block and the notes of this drawing. JSON: {"title": str, "drawing_no": str, '
    '"revision": str, "material": str, "finish": str, "general_tolerance": str, "scale": str, '
    '"mass": str, "roughness": str, "projection": "first" or "third"}. '
    "Use null for any field that is not on the drawing. Give only the JSON inside <answer></answer>."
)
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
text = processor.apply_chat_template(messages, add_generation_prompt=True)
inputs = processor(text=[text], images=[Image.open("drawing.png")], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(processor.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

With vLLM: `vllm serve deep1024/DimReader-4B` (this serves v1).

The other questions it was trained on (hole table, callouts, dimensions, envelope, turned profile) are in
[`dimbench_rfq/questions.py`](https://github.com/Deepesh1024/DimBench-RL/blob/main/dimbench_rfq/questions.py).
Every question starts with the same first sentence and ends with the same last one. Drawings were about 1400 px on
the long side.

## Training of v1

- **Base:** Qwen/Qwen3-VL-4B-Instruct.
- **Method:** GRPO (TRL), LoRA r = 16, alpha 32, on the language model's attention projections. The adapter is
  merged into these weights.
- **Run:** 400 steps, 4 prompts × 8 generations per step, 512 new tokens, learning rate 1e-5, no KL term
  (beta 0), one NVIDIA L40S, 4 h 12 min.
- **Reward:** the partial-credit score of the answer, plus 0.1 for a parseable answer in the right format.
- **Data:** 4,000 synthetic drawings of milled blocks and turned shafts, built as CAD solids with CadQuery and
  drawn with hidden-line removal. The answer key comes from the part's parameters. Some title-block cells are
  left empty (answer `null`), with decoy text nearby. No real drawings were used in training.

## Limitations of v1

- **Narrow coverage.** It was trained only on milled blocks and turned shafts on single-sheet drawings. It has
  not seen sections, detail views, GD&T frames, sheet metal, assemblies or multi-page PDFs.
- **Unseen part families.** On turned flanges, which training left out, it usually leaves the large centre bore
  out of the hole table.
- **Real drawings.** Only 44 real drawings (148 questions) have been tested. Set 1 was used to find the empty-field
  problem this run fixes, so only set 2 is a blind test, and only 9% of set 2 answers are fully right. The model often
  lists plain dimensions as callouts. Ordinate dimensions and one callout per hole also still cause errors.
- **Over-use of `null`.** On 2 real sheets it answered `null` for the part title, which was present.
- **One training run, one seed.**

Do not use its output to quote or make parts without a person checking it against the drawing.