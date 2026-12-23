"""Version 2: carry on from version 1 with two views of every drawing (LoRA, fp16), also on a GPU shared with other jobs.

    python train_v2.py --lora lora_v1 --data data_v2 --out lora_v2 --hours 2.5

The first run read text written flat well and sideways text badly, so the model now gets the drawing twice: as it is, and
turned 90 degrees. The state is saved every --save steps. A file called STOP or YIELD makes it save and exit with code 3,
and the same command carries on from there. The learning rate follows the training time used, not the clock.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
from prompt import END, FIRST, load, turn
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

a = argparse.ArgumentParser()
a.add_argument("--model", default="deep1024/dimbench-rfq-qwen3-vl-4b-grpo")
a.add_argument("--lora", default="lora_v1")
a.add_argument("--data", default="data_v2")
a.add_argument("--out", default="lora_v2")
a.add_argument("--state", default="state_v2.pt")
a.add_argument("--done", default="trained_v2.txt")
a.add_argument("--hours", type=float, default=2.5)
a.add_argument("--accum", type=int, default=8)
a.add_argument("--lr", type=float, default=1e-4)
a.add_argument("--val", type=int, default=40, help="sheets kept out of training, to follow the reading of numbers")
a.add_argument("--every", type=int, default=75, help="steps between those checks")
a.add_argument("--save", type=int, default=25)
a.add_argument("--mem-gb", type=float, default=16)
a.add_argument("--device", default="cuda")
a = a.parse_args()
cuda, state = a.device == "cuda", Path(a.state)
stop = lambda: Path("STOP").exists() or Path("YIELD").exists()

torch.manual_seed(0)
items = [json.loads(x) for x in open(f"{a.data}/items.jsonl")]
val, items = items[-a.val:], items[:-a.val]
p = AutoProcessor.from_pretrained(a.model)
if cuda:
    torch.cuda.set_per_process_memory_fraction(a.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float16 if cuda else torch.float32).to(a.device)
m.config.use_cache = False
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
m.enable_input_require_grads()
st = torch.load(state, map_location="cpu", weights_only=True) if state.exists() else None
m = PeftModel.from_pretrained(m, a.out if st else a.lora, is_trainable=True)
W = [q for q in m.parameters() if q.requires_grad]
for q in W:
    q.data = q.data.float()
opt, scaler = torch.optim.AdamW(W, lr=a.lr, weight_decay=0.0), torch.amp.GradScaler(a.device, enabled=cuda)
s, used, log = 0, 0.0, []
if st:
    opt.load_state_dict(st["opt"])
    scaler.load_state_dict(st["scaler"])
    s, used, log = st["step"], st["used"], st["log"]
print(len(items), "training sheets,", len(val), "kept out,", f"carrying on from step {s}" if st else "starting", flush=True)


def batch(x):
    prog = FIRST + x["program"] + END
    b = p(text=[turn(p) + prog], images=load(f"{a.data}/{x['id']:04d}.webp"), return_tensors="pt")
    ids = p.tokenizer(prog, add_special_tokens=False)["input_ids"]
    k = b["input_ids"].shape[1] - len(ids)
    assert b["input_ids"][0, k:].tolist() == ids, "the program is not at the end of the prompt"
    return {q: v.to(a.device) for q, v in b.items()}, torch.tensor(ids, device=a.device)


def scores(b, y):
    """The model's scores for each token of the program. Only those are computed, which saves gigabytes with two views."""
    return m(**b, logits_to_keep=len(y) + 1).logits[0, :-1].float()


def check():
    """With the right program so far, how often is the next token right, and in how many sheets are all numbers right?"""
    m.eval()
    hit = tot = whole = 0
    for x in val:
        if stop():
            leave()
        b, t = batch(x)
        with torch.no_grad(), torch.autocast(a.device, dtype=torch.float16, enabled=cuda):
            g = scores(b, t).argmax(-1)
        num = torch.tensor([bool(re.search(r"\d", p.tokenizer.decode([i]))) for i in t.tolist()], device=t.device)
        ok = (g == t)[num]
        hit, tot, whole = hit + int(ok.sum()), tot + len(ok), whole + bool(ok.all())
    m.train()
    print(f"CHECK step {s}: {hit / tot:.1%} of digits right, all right on {whole} of {len(val)} sheets", flush=True)


def leave():
    """Save the last whole step and go, at once: somebody else needs the memory."""
    save()
    print(f"SAVED at step {s}, {used / 60:.0f} min of training used", flush=True)
    raise SystemExit(3)


def save():
    m.save_pretrained(a.out)
    torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": s, "used": used, "log": log}, a.state + ".tmp")
    Path(a.state + ".tmp").replace(state)


if not st:
    check()
m.train()
steps, new, limit = len(items) // a.accum, 0, a.hours * 3600
while s < steps and used < limit:
    t0 = time.time()
    part = max(used / limit, s / steps)
    lr = a.lr * min(1, (s + 1) / 10) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * part)))
    for g in opt.param_groups:
        g["lr"] = lr
    tot = 0.0
    for x in items[s * a.accum:(s + 1) * a.accum]:
        if stop():
            leave()
        b, y = batch(x)
        with torch.autocast(a.device, dtype=torch.float16, enabled=cuda):
            loss = torch.nn.functional.cross_entropy(scores(b, y), y) / a.accum
        scaler.scale(loss).backward()
        tot += loss.item()
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(W, 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    s, used, new = s + 1, used + time.time() - t0, new + 1
    log.append(tot)
    if new == 5 or s % 25 == 0:
        peak = torch.cuda.max_memory_reserved() / 2**30 if cuda else 0
        print(f"step {s} of at most {steps}, loss {sum(log[-25:]) / len(log[-25:]):.4f}, grad {float(gn):.2f}, lr {lr:.1e}, "
              f"{used / s:.1f} s a step, {used / 60:.0f} of {a.hours * 60:.0f} min, peak {peak:.1f} GiB", flush=True)
    if s % a.save == 0:
        save()
    if s % a.every == 0:
        check()
save()
check()
Path(a.done).write_text(f"{s} steps, {used / 60:.0f} min\n")
print("TRAINED", s, "steps,", round(used / 60), "min", flush=True)
