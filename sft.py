"""Supervised warm start before GRPO: teach the answer format and the task on generated items, then run RL from the
merged weights. MechVQA (ICML 2026) found SFT then RL beat RL alone on Qwen3-VL-4B; this tests that on DimBench.

UNTESTED: written without a GPU. Smoke it first (2 steps, 16 items):
  python sft.py --model Qwen/Qwen3-VL-2B-Instruct --gen rfq --n 16 --steps 2 --out out/smoke_sft
Then the warm start for a GRPO run:
  python sft.py --model Qwen/Qwen3-VL-4B-Instruct --gen rfq --n 2000 --steps 300 --out out/sft4b
  python serve/merge_lora.py --model Qwen/Qwen3-VL-4B-Instruct --adapter out/sft4b/final --out out/sft4b_merged
  python grpo.py --model out/sft4b_merged ...

Uses items GRPO will not see (from index --offset on, default 100000), so the two stages do not train on the same
drawings. Generate them first, in the CadQuery venv:
  .venv-cad/bin/python make_3d.py --gen rfq --split train --start 100000 --n 2000 --workers 8 The completion is the answer key inside <answer></answer>, the format every scorer reads. Real sheets can be
mixed in as in grpo.py (--real nist@train); a test split is refused.
"""
import argparse
import collections

from datasets import Dataset, Image, List
from trl import SFTConfig, SFTTrainer

from common import BF16, DEVICE, FP16, MODEL, load, lora, maker, real_items

a = argparse.ArgumentParser()
a.add_argument("--model", default=MODEL); a.add_argument("--out", default="out/sft")
a.add_argument("--gen", default="rfq", help='v1, v2, 3d, rfq, or "real:<set>@train[+ocr][+tiles]" for a real-style set on disk such as real:gdtgen@train+ocr+tiles')
a.add_argument("--n", type=int, default=2000); a.add_argument("--offset", type=int, default=100000)
a.add_argument("--steps", type=int, default=300); a.add_argument("--batch", type=int, default=8)
a.add_argument("--lr", type=float, default=2e-5); a.add_argument("--seed", type=int, default=0)
a.add_argument("--bits", type=int, choices=[8], help="load the base in 8-bit for LoRA (QLoRA-style); default bf16")
a.add_argument("--real", help='real sheets to mix in, e.g. "nist@train"'); a.add_argument("--real-frac", type=float, default=0.1)
c = a.parse_args()
assert not c.real or "@train" in c.real.split("+")[0], "only a @train split may be mixed into training"  # e.g. nist@train+ocr+tiles

mk = maker(c.gen)
ex = [mk("train", c.offset + i) for i in range(c.n)]
if c.real:
    ex += real_items(c.real, round(c.n * c.real_frac / (1 - c.real_frac)))
data = Dataset.from_dict({
    "prompt": [[{"role": "user", "content": [{"type": "image"}] * len(e.get("images", [e["image"]]))
                 + [{"type": "text", "text": e["question"]}]}] for e in ex],  # one placeholder per image (+tiles: 5)
    "completion": [[{"role": "assistant", "content": [{"type": "text", "text": f"<answer>{e['answer']}</answer>"}]}]
                   for e in ex],
    "images": [e.get("images", [e["image"]]) for e in ex],
}).cast_column("images", List(Image()))
print("images per item:", dict(collections.Counter(len(x) for x in data["images"])), flush=True)

m, p = load(c.model, bits=c.bits)
print(f"bits={c.bits or 16}", flush=True)
args = SFTConfig(output_dir=c.out, max_steps=c.steps, per_device_train_batch_size=c.batch // 4 if DEVICE == "cuda" else 1,
                 gradient_accumulation_steps=4, learning_rate=c.lr, bf16=BF16, fp16=FP16, use_cpu=DEVICE == "cpu",
                 gradient_checkpointing=DEVICE == "cuda", logging_steps=1, save_steps=100, save_total_limit=2,
                 report_to="none", seed=c.seed, max_length=None)  # never cut the image tokens
t = SFTTrainer(model=m, processing_class=p, args=args, train_dataset=data, peft_config=lora())
t.train()
t.save_model(c.out + "/final")
