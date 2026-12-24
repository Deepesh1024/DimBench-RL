"""Write the answers for one set of drawings, on a GPU shared with other people.

    python answer4.py --lora lora_v3 --set tests/test4 --name r3_test4 --ask new --mem-gb 40

It saves after every group, so it can stop at any time (a file called STOP or YIELD) and carry on later. It only saves text. Nothing a model writes is run here.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from prompt4 import ASK, OLD, load
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, StoppingCriteria, StoppingCriteriaList

a = argparse.ArgumentParser()
a.add_argument("--model", default="deep1024/dimbench-rfq-qwen3-vl-4b-grpo")
a.add_argument("--lora", required=True)
a.add_argument("--set", required=True)
a.add_argument("--name", required=True)
a.add_argument("--ask", choices=("new", "old"), required=True, help="old: the question the second model was trained on")
a.add_argument("--max-new", type=int, default=640)
a.add_argument("--batch", type=int, default=32, help="answers at a time; halved by itself when the memory is not enough")
a.add_argument("--samples", type=int, default=0, help="this many different answers for each drawing, instead of the one greedy answer")
a.add_argument("--temp", type=float, default=0.7)
a.add_argument("--mem-gb", type=float, default=16)
a.add_argument("--device", default="cuda")
a = a.parse_args()
cuda, each = a.device == "cuda", max(1, a.samples)
if cuda:
    torch.cuda.set_per_process_memory_fraction(a.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
p = AutoProcessor.from_pretrained(a.model)
p.tokenizer.padding_side = "left"
m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float16 if cuda else torch.float32).to(a.device)
m = PeftModel.from_pretrained(m, a.lora, torch_device="cpu").to(a.device).merge_and_unload().eval()
head = p.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": ASK if a.ask == "new" else OLD}]}], tokenize=False, add_generation_prompt=True)
part, t = Path(f"part_{a.name}.jsonl"), time.time()
seen = {json.loads(x)["id"] for x in part.read_text().splitlines()} if part.exists() else set()
todo = [x["id"] for x in map(json.loads, open(f"{a.set}/items.jsonl")) if x["id"] not in seen]
ends = {p.tokenizer.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")}
how = dict(do_sample=True, temperature=a.temp, top_p=1.0, top_k=0) if a.samples else dict(do_sample=False, temperature=None, top_p=None, top_k=None)


def gone():
    return Path("STOP").exists() or Path("YIELD").exists()


class Leave(StoppingCriteria):
    """Looks for the STOP and YIELD files after every token, so that the memory is given back within a second or so."""
    def __call__(self, ids, scores, **k):
        return torch.full((ids.shape[0],), gone(), dtype=torch.bool, device=ids.device)


while todo:
    now, share = todo[:max(1, a.batch // each)], min(each, a.batch)
    out, full = {i: [] for i in now}, False
    try:
        b = p(text=[head] * len(now), images=[load(f"{a.set}/{i:03d}.png") for i in now], padding=True, return_tensors="pt").to(a.device)
        torch.manual_seed(now[0])
        while len(out[now[0]]) < each:
            k = min(share, each - len(out[now[0]]))
            with torch.inference_mode():
                g = m.generate(**b, max_new_tokens=a.max_new, num_return_sequences=k, stopping_criteria=StoppingCriteriaList([Leave()]), **how)[:, b["input_ids"].shape[1]:].tolist()
            if gone():
                raise SystemExit(3)
            for n, i in enumerate(now):
                out[i] += g[n * k:(n + 1) * k]
    except torch.cuda.OutOfMemoryError:
        full = True
    if full:
        if a.batch == 1:
            raise SystemExit("not enough memory even for one answer at a time")
        b = g = out = None
        torch.cuda.empty_cache()
        a.batch //= 2
        print("too big, now", a.batch, "at a time", flush=True)
        continue
    with part.open("a") as f:
        lines = ""
        for i in now:
            for o in out[i]:
                n = next((k + 1 for k, q in enumerate(o) if q in ends), len(o))  # what follows the first end token is padding
                lines += json.dumps({"id": i, "text": p.tokenizer.decode(o[:n], skip_special_tokens=True), "tokens": n, "cut_off": n >= a.max_new}) + "\n"
        f.write(lines)
    todo = todo[len(now):]
rows = part.read_text()
Path(f"codes_{a.name}.jsonl").write_text(rows)
print("ANSWERED", a.name, rows.count("\n"), "answers,", round(time.time() - t), "s, peak", round(torch.cuda.max_memory_reserved() / 2**30, 1) if cuda else 0, "GiB", flush=True)
