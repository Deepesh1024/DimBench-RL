import torch
from datasets import Dataset, Image, List
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoProcessor

from drawings import make

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32


def user_turn(q):
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]


def maker(gen="v1"):
    if gen == "v2":
        from drawings2 import make as m2
        return m2
    if gen == "3d":
        from dimbench3d.disk import make as m3
        return m3
    if gen == "rfq":
        from dimbench_rfq.disk import make as mr
        return mr
    return make


def dataset(split, n, gen="v1"):
    mk = maker(gen)
    ex = [mk(split, i) for i in range(n)]
    cols = {"prompt": [[{"role": "user", "content": e["question"]}] for e in ex],
            "images": [[e["image"]] for e in ex],
            "answer": [e["answer"] for e in ex],
            "tol": [e.get("tol", 0.0051) for e in ex],
            "kind": [e["kind"] for e in ex]}
    if any("scorer" in e for e in ex):  # JSON answers with partial credit (DimBench-RFQ)
        cols["scorer"] = [e.get("scorer") for e in ex]
    return Dataset.from_dict(cols).cast_column("images", List(Image()))


def lora():
    return LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)")


def load(model=MODEL, adapter=None):
    m = AutoModelForImageTextToText.from_pretrained(model, dtype=DTYPE).to(DEVICE)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter).to(DEVICE)
    p = AutoProcessor.from_pretrained(model)
    p.tokenizer.padding_side = "left"
    return m.eval(), p


@torch.no_grad()
def generate(m, p, items, max_new, sample=0):
    texts = [p.apply_chat_template(user_turn(e["question"]), tokenize=False, add_generation_prompt=True)
             for e in items]
    x = p(text=texts, images=[[e["image"]] for e in items], padding=True, return_tensors="pt").to(m.device)
    kw = dict(do_sample=True, temperature=1.0, num_return_sequences=sample) if sample else dict(do_sample=False)
    out = m.generate(**x, max_new_tokens=max_new, **kw)
    return p.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
