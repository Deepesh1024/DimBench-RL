import functools
import os

import torch
from datasets import Dataset, Image, List
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoProcessor

from drawings import make

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda" and "LOCAL_RANK" in os.environ:  # started by torchrun: one process per GPU
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
# bf16 needs compute capability 8 or more (A100, L40S, H100; ROCm's MI300X reports 9). Older GPUs such as Kaggle's
# T4 (7.5) fall back to fp16; that is only for pipeline dry runs (kaggle/), every reported run used bf16.
BF16 = DEVICE == "cuda" and torch.cuda.get_device_capability()[0] >= 8
FP16 = DEVICE == "cuda" and not BF16
DTYPE = torch.bfloat16 if BF16 else torch.float16 if FP16 else torch.float32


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
    if gen.startswith("real:"):  # a real-style set on disk, e.g. "real:gdtgen@train+ocr+tiles" (make_gdt.py)
        from dimbench_rfq.real import count, make as mreal
        name = gen[5:]
        assert "@train" in name.split("+")[0], "train on a @train split only"

        def mk(split, i):
            assert i < count(name), f"{name} has {count(name)} items, item {i} asked for"
            return mreal(name, i)
        return mk
    assert gen == "v1", gen
    return make


def real_items(name, k):
    """k items cycled from a real set split, e.g. "nist@train" (dimbench_rfq.real), for mixing into training."""
    from dimbench_rfq.real import count, make
    m = count(name)
    return [make(name, i % m) for i in range(k)]


def dataset(split, n, gen="v1", real=None, real_frac=0.0):
    """n generated items; with real="nist@train", real sheets are added so they make up real_frac of the dataset
    (cycled, so a handful of sheets is repeated). The real items keep their own scorer."""
    mk = maker(gen)
    if gen == "rfq" and not real:  # keep file paths and decode when a batch is built
        mk = functools.partial(mk, lazy=True)
    ex = [mk(split, i) for i in range(n)]
    if real and real_frac > 0:
        ex += real_items(real, round(n * real_frac / (1 - real_frac)))
    cols = {"prompt": [[{"role": "user", "content": e["question"]}] for e in ex],
            "images": [e.get("images", [e["image"]]) for e in ex],  # +tiles items carry five
            "answer": [e["answer"] for e in ex],
            "tol": [e.get("tol", 0.0051) for e in ex],
            "kind": [e["kind"] for e in ex]}
    if any("scorer" in e for e in ex):  # JSON answers with partial credit (DimBench-RFQ)
        cols["scorer"] = [e.get("scorer") for e in ex]
    return Dataset.from_dict(cols).cast_column("images", List(Image()))


def lora():
    return LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)")


def load(model=MODEL, adapter=None, bits=None):
    """bits=8: load the language model in 8-bit (bitsandbytes LLM.int8) for LoRA training on a quantized base, the
    QLoRA recipe with 8-bit instead of 4-bit weights. The vision encoder and lm_head stay in bf16. TRL 1.19's GRPO and
    SFT trainers attach the LoRA adapter and keep its weights in bf16 for a quantized base; they do not call PEFT's
    prepare_model_for_kbit_training. Needs bitsandbytes. The adapter is later merged into the bf16 base
    (serve/merge_lora.py), as for the bf16 runs."""
    if bits:
        assert bits == 8 and DEVICE == "cuda", "only 8-bit, and only on a GPU"
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"])
        m = AutoModelForImageTextToText.from_pretrained(model, dtype=DTYPE, quantization_config=q, device_map={"": 0})
    else:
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
