---
base_model: Qwen/Qwen3-VL-4B-Instruct
library_name: peft
license: apache-2.0
tags:
  - lora
  - grpo
---

# LoRA adapter for DimBench-RFQ Qwen3-VL-4B (GRPO)

This folder holds the LoRA adapter (r = 16, alpha 32, on the language model's attention projections) that the
merged weights in the [repository root](https://huggingface.co/deep1024/dimbench-rfq-qwen3-vl-4b-grpo) were built from. Use the merged weights unless you need the
adapter itself, for example to apply it to your own copy of the base model:

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3-VL-4B-Instruct", dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "deep1024/dimbench-rfq-qwen3-vl-4b-grpo", subfolder="adapter")
processor = AutoProcessor.from_pretrained("deep1024/dimbench-rfq-qwen3-vl-4b-grpo")
```

Results, prompt format, training details and limitations are in the [main model card](https://huggingface.co/deep1024/dimbench-rfq-qwen3-vl-4b-grpo).
