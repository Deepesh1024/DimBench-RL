"""Merge the GRPO LoRA adapter into the base weights so vLLM can serve one plain checkpoint.

Runs in the serving venv on purpose: the merged checkpoint is then written by the same
transformers version that vLLM reads it with.

  python serve/merge_lora.py --adapter out/grpo/final --out out/grpo_merged
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

a = argparse.ArgumentParser()
a.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
a.add_argument("--adapter", default="out/grpo/final")
a.add_argument("--out", default="out/grpo_merged")
c = a.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
m = AutoModelForImageTextToText.from_pretrained(c.model, dtype=torch.bfloat16).to(dev)
m = PeftModel.from_pretrained(m, c.adapter).merge_and_unload()
m.save_pretrained(c.out)
AutoProcessor.from_pretrained(c.model).save_pretrained(c.out)
print(f"merged {c.adapter} into {c.model} -> {c.out}")
