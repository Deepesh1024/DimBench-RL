---
license: apache-2.0
base_model: Qwen/Qwen3-VL-4B-Instruct
library_name: transformers
pipeline_tag: image-text-to-text
datasets:
  - deep1024/dimbench-rfq
language:
  - en
tags:
  - vision-language-model
  - engineering-drawings
  - manufacturing
  - grpo
  - reinforcement-learning
  - qwen3-vl
  - cad
---

# DimBench-RFQ Qwen3-VL-4B (GRPO)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Deepesh1024/DimBench-RL/blob/main/demo.ipynb)

Try it on your own drawing in a Colab notebook on a free T4 GPU, or see examples at
[dimbench-rl.vercel.app](https://dimbench-rl.vercel.app).

Qwen3-VL-4B-Instruct trained with GRPO to read machining drawings the way a quotation engineer does. Given a
drawing, it returns the title block, printed dimensions, hole and thread callouts, the hole table, the stock
envelope or a shaft's turned profile, as JSON. When a title-block field is not on the drawing, it answers `null`
instead of making one up.

This is a research model. Code, benchmark and full write-ups:
[github.com/Deepesh1024/DimBench-RL](https://github.com/Deepesh1024/DimBench-RL). The benchmark is the
[deep1024/dimbench-rfq](https://huggingface.co/datasets/deep1024/dimbench-rfq) dataset, and you can score any model
on it with [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval): `--tasks dimbench_rfq`.

## Results

Mean partial-credit score (every field scored separately; invented fields count against).

| evaluation | this model | Qwen3-VL-4B, untrained | Qwen3-VL-8B, untrained |
|---|---|---|---|
| synthetic RFQ drawings, `test` (500) | **90.0%** | 79.6% | 82.0% |
| synthetic RFQ drawings, `hard`: unseen sheet style and part family (500) | **72.3%** | 64.7% | 71.8% |
| real open-hardware drawings (35 questions, 10 drawings) | **87.7%** | 81.7% | 80.9% |

- Against the untrained 8B on `test`: +8.1 points, paired sign-flip p = 1e-05. On `hard` the two are level
  (p = 0.62).
- Against the untrained 4B on the real drawings: +6.0 points, p = 0.0081.
- On the real drawings it fills in 4 of 53 title-block fields that are empty on the sheet. The untrained 4B
  fills in 12 with the same question, and 33 when the question does not ask for `null`.

## Use

The model was trained on one image and one question per turn, with the question phrased exactly as below. Answers
come back inside `<answer></answer>`.

```python
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

repo = "deep1024/dimbench-rfq-qwen3-vl-4b-grpo"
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

With vLLM: `vllm serve deep1024/dimbench-rfq-qwen3-vl-4b-grpo`.

The other questions it was trained on (hole table, callouts, dimensions, envelope, turned profile) are in
[`dimbench_rfq/questions.py`](https://github.com/Deepesh1024/DimBench-RL/blob/main/dimbench_rfq/questions.py).
Every question starts with the same first sentence and ends with the same last one. Drawings were about 1400 px on
the long side.

## Training

- **Base:** Qwen/Qwen3-VL-4B-Instruct.
- **Method:** GRPO (TRL), LoRA r = 16, alpha 32, on the language model's attention projections. The adapter is
  merged into these weights.
- **Run:** 400 steps, 4 prompts × 8 generations per step, 512 new tokens, learning rate 1e-5, no KL term
  (beta 0), one NVIDIA L40S, 4 h 12 min.
- **Reward:** the partial-credit score of the answer, plus 0.1 for a parseable answer in the right format.
- **Data:** 4,000 synthetic drawings of milled blocks and turned shafts, built as CAD solids with CadQuery and
  drawn with hidden-line removal. The answer key comes from the part's parameters. Some title-block cells are
  left empty (answer `null`), with decoy text nearby. No real drawings were used in training.

## Limitations

- **Narrow coverage.** It was trained only on milled blocks and turned shafts on single-sheet drawings. It has
  not seen sections, detail views, GD&T frames, sheet metal, assemblies or multi-page PDFs.
- **Unseen part families.** On turned flanges, which training left out, it usually leaves the large centre bore
  out of the hole table.
- **Real drawings.** The real-drawing evaluation has only 35 questions. Those sheets were also used to find the
  empty-field problem this run fixes, so they are not a blind test. Real-drawing habits such as ordinate
  dimensions and one callout per hole still cause errors.
- **Over-use of `null`.** On 2 real sheets it answered `null` for the part title, which was present.
- **One training run, one seed.**

Do not use its output to quote or make parts without a person checking it against the drawing.
