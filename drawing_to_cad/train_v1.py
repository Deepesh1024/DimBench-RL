"""Version 1: fine-tune a vision-language model to write the CadQuery program of a drawing, one view (LoRA, one 16 GB GPU, fp16).

    python train_v1.py --model deep1024/dimbench-rfq-qwen3-vl-4b-grpo --out lora_v1 --hours 1 --no-merge

A plain PyTorch loop: one sheet at a time, gradients summed over --accum sheets, loss only on the program.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from programs import ASK
from transformers import AutoModelForImageTextToText, AutoProcessor

a = argparse.ArgumentParser()
a.add_argument("--model", required=True)
a.add_argument("--data", default="train")
a.add_argument("--out", default="lora_v1")
a.add_argument("--n", type=int, default=2400)
a.add_argument("--epochs", type=float, default=1.0)
a.add_argument("--accum", type=int, default=8)
a.add_argument("--lr", type=float, default=1e-4)
a.add_argument("--hours", type=float, default=2.5, help="stop and save after this long; the schedule is fitted to it")
a.add_argument("--mem-gb", type=float, default=0, help="on a shared GPU: never use more than this much of its memory")
a.add_argument("--no-merge", action="store_true", help="save only the LoRA")
a.add_argument("--check", action="store_true", help="only show what the loss is computed on, without loading the model")
a = a.parse_args()

torch.manual_seed(0)
items = [json.loads(x) for x in open(f"{a.data}/items.jsonl")][:a.n]
seen = {json.dumps(json.loads(x)["part"], sort_keys=True) for x in open("tests/set1/items.jsonl")}
items = [x for x in items if json.dumps(x["part"], sort_keys=True) not in seen]  # no test part may be trained on
print(len(items), "training sheets", flush=True)
p = AutoProcessor.from_pretrained(a.model)
end = "<|im_end|>"  # what the chat template puts after an answer


def batch(x):
    turn = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ASK}]}]
    head = p.apply_chat_template(turn, tokenize=False, add_generation_prompt=True)
    img = [Image.open(f"{a.data}/{x['id']:04d}.webp").convert("RGB")]
    b = p(text=[head + x["program"] + end], images=img, return_tensors="pt")
    k = b["input_ids"].shape[1] - len(p.tokenizer(x["program"] + end, add_special_tokens=False)["input_ids"])
    y = b["input_ids"].clone()
    y[:, :k] = -100
    return b, y


if a.check:
    for x in items[:2]:
        b, y = batch(x)
        kept = p.tokenizer.decode(y[y != -100])
        full = p.tokenizer.decode(b["input_ids"][0])
        print(b["input_ids"].shape[1], "tokens,", int((y != -100).sum()), "with loss; loss text is the program:", kept == x["program"] + end)
        print("prompt ends with", repr(full[full.index(x["program"]) - 40:full.index(x["program"])]), "stop token", p.tokenizer.eos_token)
    raise SystemExit
if a.mem_gb:
    torch.cuda.set_per_process_memory_fraction(a.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float16).to("cuda")
m.config.use_cache = False
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
m.enable_input_require_grads()
m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                 target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"))
W = [q for q in m.parameters() if q.requires_grad]
for q in W:
    q.data = q.data.float()  # the scaler needs 32-bit trainable weights
m.train()
opt, scaler = torch.optim.AdamW(W, lr=a.lr, weight_decay=0.0), torch.amp.GradScaler("cuda")
order = []
while len(order) < a.n * a.epochs:
    order += random.Random(len(order)).sample(range(len(items)), len(items))
order = order[:int(len(items) * a.epochs)]
steps, t0, done, run = len(order) // a.accum, time.time(), 0, []
for s in range(steps):
    if s == 6:  # fit the schedule to the time limit
        per = (time.time() - t1) / 5
        steps = min(steps, max(20, int((a.hours * 3600 - (time.time() - t0)) / per) + s))
        print(f"{per:.1f} s a step, {steps} steps planned, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    if s >= steps or Path("STOP").exists():
        break
    if s == 1:
        t1 = time.time()
    lr = a.lr * min(1, (s + 1) / 10) * (0.5 + 0.5 * math.cos(math.pi * s / steps))
    for g in opt.param_groups:
        g["lr"] = lr
    tot = 0.0
    for i in order[s * a.accum:(s + 1) * a.accum]:
        b, y = batch(items[i])
        b, y = {q: v.to("cuda") for q, v in b.items()}, y.to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            loss = m(**b, labels=y).loss / a.accum
        scaler.scale(loss).backward()
        tot += loss.item()
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(W, 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    run.append(tot)
    if s < 6 or s % 10 == 9:
        print(f"step {s + 1}/{steps} loss {sum(run[-10:]) / len(run[-10:]):.4f} grad {float(gn):.2f} lr {lr:.1e} {(time.time() - t0) / 60:.1f} min", flush=True)
    if s % 50 == 49:
        m.save_pretrained(a.out)
m.save_pretrained(a.out)
print("TRAINED", len(run), "steps", round((time.time() - t0) / 60, 1), "min", flush=True)
if a.no_merge:
    raise SystemExit
del opt, W
torch.cuda.empty_cache()
m = m.merge_and_unload()  # one plain fp16 checkpoint for vLLM
m.config.use_cache = True
m.save_pretrained(a.out + "_merged")
p.save_pretrained(a.out + "_merged")
