"""Merge the GRPO LoRA adapter into the base weights so vLLM can serve one plain checkpoint.

Runs in the serving venv on purpose: the merged checkpoint is then written by the same
transformers version that vLLM reads it with.

  python serve/merge_lora.py --adapter out/grpo/final --out out/grpo_merged
  python serve/merge_lora.py --adapter out/grpo4b_v2/final --out out/grpo4b_v2_merged

The base model is read from the adapter's adapter_config.json unless --model is given.
"""
import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

a = argparse.ArgumentParser()
a.add_argument("--model", help="base model; default: the one recorded in the adapter")
a.add_argument("--adapter", default="out/grpo/final")
a.add_argument("--out", default="out/grpo_merged")
c = a.parse_args()
base = json.load(open(os.path.join(c.adapter, "adapter_config.json")))["base_model_name_or_path"]
if c.model and c.model != base:  # a warning, not an error: the same model can be named by hub id or by local path
    print(f"warning: --model {c.model} differs from the adapter's recorded base {base}; "
          f"loading fails with a shape mismatch if they are different models")
c.model = c.model or base

dev = "cuda" if torch.cuda.is_available() else "cpu"
m = AutoModelForImageTextToText.from_pretrained(c.model, dtype=torch.bfloat16).to(dev)
m = PeftModel.from_pretrained(m, c.adapter).merge_and_unload()
m.save_pretrained(c.out)
AutoProcessor.from_pretrained(c.model).save_pretrained(c.out)
print(f"merged {c.adapter} into {c.model} -> {c.out}")
