"""Write each model's answers for the test sheets with plain transformers, on a GPU shared with other people.

    python answer.py --model deep1024/dimbench-rfq-qwen3-vl-4b-grpo --lora lora_v2 --views 2 --name v2_set2 --set tests/set2

It saves after every sheet, so it can stop at any time (a file called STOP or YIELD) and carry on later. It only saves text. Nothing a model writes is run here.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from prompt import load, turn
from transformers import AutoModelForImageTextToText, AutoProcessor, StoppingCriteria, StoppingCriteriaList

a = argparse.ArgumentParser()
a.add_argument("--model", required=True)
a.add_argument("--lora")
a.add_argument("--name", required=True)
a.add_argument("--set", default="tests/set2", help="folder with items.jsonl and the drawings that make_set.py draws")
a.add_argument("--views", type=int, default=1, help="2: also show the drawing turned 90 degrees, as in the second training")
a.add_argument("--max-new", type=int, default=640)
a.add_argument("--mem-gb", type=float, default=16)
a.add_argument("--bits", type=int, default=16, help="4: load the language part in 4 bits, for a crowded GPU; compare only with other 4-bit answers")
a.add_argument("--batch", type=int, default=32, help="drawings at a time; halved by itself when the memory is not enough")
a.add_argument("--device", default="cuda")
a = a.parse_args()
if a.batch > 1:
    a.mem_gb = 38  # but always leave 8 GB of what is free now to the other jobs
if a.device == "cuda":
    a.mem_gb = min(a.mem_gb, max(11, torch.cuda.mem_get_info()[0] / 2**30 - 8))
    torch.cuda.set_per_process_memory_fraction(a.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
p = AutoProcessor.from_pretrained(a.model)
if a.bits == 4:
    from transformers import BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                           llm_int8_skip_modules=["visual", "model.visual", "lm_head"])
    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float16, quantization_config=q, device_map={"": 0})
else:
    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float16 if a.device == "cuda" else torch.float32).to(a.device)
if a.lora:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.lora)
    m = m if a.bits == 4 else m.merge_and_unload()
m.eval()
head = turn(p, a.views)
part = Path(f"part_{a.name}.jsonl")
rows, t = [json.loads(x) for x in part.read_text().splitlines()] if part.exists() else [], time.time()
seen = {r["id"] for r in rows}
todo = [x for x in map(json.loads, open(f"{a.set}/items.jsonl")) if x["id"] not in seen]
p.tokenizer.padding_side = "left"
ends = {p.tokenizer.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")}
gone = lambda: Path("STOP").exists() or Path("YIELD").exists()


class Leave(StoppingCriteria):
    """Looks for the STOP and YIELD files after every token, so that the memory is given back within a second or so."""
    def __call__(self, ids, scores, **k):
        return torch.full((ids.shape[0],), gone(), dtype=torch.bool, device=ids.device)


while todo:
    if gone():
        raise SystemExit(3)
    now = todo[:a.batch]
    try:
        b = p(text=[head] * len(now), images=[load(f"{a.set}/{x['id']:03d}.png", a.views) for x in now], padding=True, return_tensors="pt").to(a.device)
        with torch.inference_mode():
            out = m.generate(**b, max_new_tokens=a.max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                             stopping_criteria=StoppingCriteriaList([Leave()]))[:, b["input_ids"].shape[1]:].tolist()
    except torch.cuda.OutOfMemoryError:
        if a.batch == 1:
            raise
        b = out = None
        torch.cuda.empty_cache()
        a.batch //= 2
        print("too big, now", a.batch, "at a time", flush=True)
        continue
    if gone():
        raise SystemExit(3)
    for x, o in zip(now, out):
        n = next((k + 1 for k, t in enumerate(o) if t in ends), len(o))  # what follows the first end token is padding
        text = p.tokenizer.decode(o[:n], skip_special_tokens=True)
        rows.append({"id": x["id"], "text": text, "answer": text, "tokens": n, "cut_off": n >= a.max_new, "round": 1})
        with part.open("a") as f:
            f.write(json.dumps(rows[-1]) + "\n")
    todo = todo[len(now):]
Path(f"results/codes_{a.name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print("ASKED", a.name, "peak", round(torch.cuda.max_memory_reserved() / 2**30, 1) if a.device == "cuda" else 0, "GiB,", len(rows), "sheets,", round(time.time() - t), "s; cut off:", sum(r["cut_off"] for r in rows), flush=True)
