"""Trains version 3 of drawing to CAD on a GPU shared with other people (LoRA, fp16), carrying on from version 2.

    python train4.py --lora lora_v2 --out lora_v3 --hours 8 --mem-gb 40

One step is always --accum sheets. At the start it tries a few ways to run a step (how many sheets at once, with or without computing
things twice to save memory), without changing the model, and keeps the fastest one that fits. All ways give the same step up to rounding.
The state is saved every --save steps. A file called STOP or YIELD makes it save and exit with code 3; the same command carries on.
"""
import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from prompt4 import ASK, load
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

FIRST, END = "import cadquery as cq\n", "<|im_end|>"
a = argparse.ArgumentParser()
a.add_argument("--model", default="deep1024/dimbench-rfq-qwen3-vl-4b-grpo")
a.add_argument("--lora", default="lora_v2")
a.add_argument("--data", default="data4")
a.add_argument("--out", default="lora_v3")
a.add_argument("--state", default="state4.pt")
a.add_argument("--done", default="trained4.txt")
a.add_argument("--hours", type=float, default=8)
a.add_argument("--accum", type=int, default=8)
a.add_argument("--lr", type=float, default=1e-4)
a.add_argument("--val", type=int, default=64, help="sheets kept out of training, to follow the reading of numbers")
a.add_argument("--every", type=int, default=125)
a.add_argument("--save", type=int, default=25)
a.add_argument("--mem-gb", type=float, default=16)
a.add_argument("--way", help="for tests: sheets at once and 0 or 1 for saving memory, such as 2,0; without it the fastest way is looked for")
a.add_argument("--device", default="cuda")
a = a.parse_args()
cuda, state = a.device == "cuda", Path(a.state)
half = torch.float16 if cuda else torch.float32
WAYS = [(4, 0), (2, 0), (1, 0), (4, 1), (1, 1)]  # sheets at once, save memory


def gone():
    return Path("STOP").exists() or Path("YIELD").exists()


torch.manual_seed(0)
items = [json.loads(x) for x in open(f"{a.data}/items.jsonl")]
val, items = items[-a.val:], items[:-a.val]
p = AutoProcessor.from_pretrained(a.model)
p.tokenizer.padding_side = "left"  # so that every program ends at the end of its row
if cuda:
    torch.cuda.set_per_process_memory_fraction(a.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
base = AutoModelForImageTextToText.from_pretrained(a.model, dtype=half).to(a.device)
base.config.use_cache = False
st = torch.load(state, map_location="cpu", weights_only=True) if state.exists() else None
m = PeftModel.from_pretrained(base, a.out if st else a.lora, is_trainable=True, torch_device="cpu").to(a.device)
P = [q for q in m.parameters() if q.requires_grad]
for q in P:
    q.data = q.data.float()
opt, scaler = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.0), torch.amp.GradScaler(a.device, enabled=cuda)
s, used, log = 0, 0.0, []
if st:
    opt.load_state_dict(st["opt"])
    scaler.load_state_dict(st["scaler"])
    s, used, log = st["step"], st["used"], st["log"]
print(len(items), "training sheets,", len(val), "kept out,", f"carrying on from step {s}" if st else "starting", flush=True)
digit = torch.tensor([bool(re.search(r"\d", q)) for q in p.tokenizer.batch_decode([[i] for i in range(len(p.tokenizer))])], device=a.device)  # tokens with a digit in them
head = p.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": ASK}]}], tokenize=False, add_generation_prompt=True)


def batch(xs):
    """Some sheets as one input, made on the CPU by a helper thread."""
    progs = [x["program"] + END for x in xs]
    assert all(q.startswith(FIRST) for q in progs)
    b = p(text=[head + q for q in progs], images=[load(f"{a.data}/{x['image']}") for x in xs], padding=True, return_tensors="pt")
    ys = [p.tokenizer(q, add_special_tokens=False)["input_ids"] for q in progs]
    for row, y in zip(b["input_ids"].tolist(), ys):
        assert row[-len(y):] == y, "the program is not at the end of the prompt"
    if cuda:
        b = {q: v.pin_memory() for q, v in b.items()}
    return dict(b), [torch.tensor(y) for y in ys]


helpers = ThreadPoolExecutor(1)  # only one, since two threads must not share the tokenizer


def batches(groups, ahead=6):
    """The inputs in order, a few of them prepared ahead, so that the GPU does not wait."""
    groups, line = iter(groups), []
    while True:
        while len(line) < ahead and (g := next(groups, None)) is not None:
            line.append(helpers.submit(batch, g))
        if not line:
            return
        b, ys = line.pop(0).result()
        yield {q: v.to(a.device, non_blocking=True) for q, v in b.items()}, [y.to(a.device) for y in ys]


def scores(b, ys):
    """The model's scores for each token of each program; only those are computed, which saves gigabytes."""
    n = max(map(len, ys))
    out = m(**b, logits_to_keep=n + 1).logits.float()
    return [out[i, n - len(y):n] for i, y in enumerate(ys)]


def save():
    m.save_pretrained(a.out)
    torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": s, "used": used, "log": log}, a.state + ".tmp")
    Path(a.state + ".tmp").replace(state)


def leave():
    """Save the last whole step and go, at once: somebody else needs the memory."""
    save()
    print(f"SAVED at step {s}, {used / 60:.0f} min of training used", flush=True)
    helpers.shutdown(wait=False, cancel_futures=True)
    raise SystemExit(3)


def check():
    """With the right program so far: how often is the next digit right, and on how many sheets are all of them right?"""
    m.eval()
    hit = tot = whole = 0
    for b, ys in batches([x] for x in val):
        if gone():
            leave()
        with torch.no_grad(), torch.autocast(a.device, dtype=half, enabled=cuda):
            g = scores(b, ys)[0].argmax(-1)
        ok = (g == ys[0])[digit[ys[0]]]
        hit, tot, whole = hit + int(ok.sum()), tot + len(ok), whole + bool(ok.all())
    m.train()
    print(f"CHECK step {s}: {hit / tot:.1%} of digits right, all right on {whole} of {len(val)} sheets", flush=True)


def use(w):
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}) if w[1] else base.gradient_checkpointing_disable()
    return w


def grads(xs, w):
    """Adds up the gradients of these sheets, w[0] of them at a time. Each sheet counts the same, whatever the grouping."""
    tot = torch.zeros((), device=a.device)
    for b, ys in batches(xs[i:i + w[0]] for i in range(0, len(xs), w[0])):
        if gone():
            leave()
        with torch.autocast(a.device, dtype=half, enabled=cuda):
            loss = sum(torch.nn.functional.cross_entropy(q, y) for q, y in zip(scores(b, ys), ys)) / a.accum
        scaler.scale(loss).backward()
        tot += loss.detach()
    return tot.item()


def fastest():
    """Times each way on the same sheets, twice, and takes the better time. The gradients are thrown away, so nothing is learned here."""
    best = None
    for w in WAYS:
        t = 1e9
        try:
            use(w)
            torch.cuda.reset_peak_memory_stats() if cuda else None
            for _ in range(2):
                t0 = time.time()
                grads(items[:a.accum], w)
                opt.zero_grad(set_to_none=True)
                t = min(t, time.time() - t0)
        except torch.cuda.OutOfMemoryError:
            t = None
        opt.zero_grad(set_to_none=True)
        peak = torch.cuda.max_memory_reserved() / 2**30 if cuda else 0
        torch.cuda.empty_cache() if cuda else None
        print(f"TRY {w[0]} at once, {'saving memory' if w[1] else 'full memory'}: " + (f"{t:.1f} s a step, {peak:.1f} GiB" if t else "does not fit"), flush=True)
        if t and (best is None or t < best[0]):
            best = (t, w)
    print(f"USING {best[1][0]} at once, {'saving memory' if best[1][1] else 'full memory'}", flush=True)
    return best[1]


m.train()
way = use(tuple(map(int, a.way.split(","))) if a.way else fastest())
if s == 0:
    check()
steps, new, limit = len(items) // a.accum, 0, a.hours * 3600
torch.cuda.reset_peak_memory_stats() if cuda else None
while s < steps and used < limit:
    t0 = time.time()
    part = max(used / limit, s / steps)
    lr = a.lr * min(1, (s + 1) / 10) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * part)))
    for g in opt.param_groups:
        g["lr"] = lr
    full = False
    try:
        tot = grads(items[s * a.accum:(s + 1) * a.accum], way)
    except torch.cuda.OutOfMemoryError:
        full = True
    if full:  # throw this step's gradients away and do it again in the smallest way
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        if way == (1, 1):
            save()
            raise SystemExit("not enough memory even for one sheet at a time")
        way = use((1, 1))
        print(f"TOO BIG at step {s + 1}, going on with one at a time, saving memory", flush=True)
        continue
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(P, 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    s, used, new = s + 1, used + time.time() - t0, new + 1
    log.append(tot)
    if new == 5 or s % 25 == 0:
        peak = torch.cuda.max_memory_reserved() / 2**30 if cuda else 0
        left = (steps - s) * used / s / 60
        print(f"step {s} of at most {steps}, loss {sum(log[-25:]) / len(log[-25:]):.4f}, grad {float(gn):.2f}, lr {lr:.1e}, {used / s:.1f} s a step, "
              f"about {left:.0f} min left, peak {peak:.1f} GiB", flush=True)
    if s % a.save == 0:
        save()
    if s % a.every == 0:
        check()
save()
check()
Path(a.done).write_text(f"{s} steps, {used / 60:.0f} min\n")
print("TRAINED", s, "steps,", round(used / 60), "min", flush=True)
