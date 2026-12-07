import argparse, json
from datasets import Dataset, Image, List
from trl import DPOConfig, DPOTrainer
from common import DEVICE, MODEL, load, lora, maker

a = argparse.ArgumentParser()
a.add_argument("--model", default=MODEL); a.add_argument("--pairs", default="pairs.jsonl")
a.add_argument("--out", default="out/dpo"); a.add_argument("--epochs", type=float, default=2)
a.add_argument("--batch", type=int, default=4); a.add_argument("--max-steps", type=int, default=-1)
a.add_argument("--seed", type=int, default=0)
c = a.parse_args()
rows = [json.loads(x) for x in open(c.pairs)]
ex = [maker(r.get("gen", "v1"))("train", r["i"]) for r in rows]  # pairs made before "gen" was recorded are v1
turn = lambda role, s: [{"role": role, "content": s}]
ds = Dataset.from_dict({"prompt": [turn("user", e["question"]) for e in ex],
                        "chosen": [turn("assistant", r["chosen"]) for r in rows],
                        "rejected": [turn("assistant", r["rejected"]) for r in rows],
                        "images": [[e["image"]] for e in ex]}).cast_column("images", List(Image()))
m, p = load(c.model)
args = DPOConfig(output_dir=c.out, num_train_epochs=c.epochs, max_steps=c.max_steps, beta=0.1, max_length=None,
                 per_device_train_batch_size=c.batch, gradient_accumulation_steps=2, learning_rate=1e-5,
                 bf16=DEVICE == "cuda", use_cpu=DEVICE == "cpu", gradient_checkpointing=DEVICE == "cuda",
                 logging_steps=1, report_to="none", seed=c.seed)
t = DPOTrainer(model=m, args=args, processing_class=p, train_dataset=ds, peft_config=lora())
t.train()
t.save_model(c.out + "/final")
