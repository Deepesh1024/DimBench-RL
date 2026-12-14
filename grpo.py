import argparse
import collections
from trl import GRPOConfig, GRPOTrainer
from common import DEVICE, MODEL, dataset, load, lora
from scoring import reward_correct, reward_format

a = argparse.ArgumentParser()
a.add_argument("--model", default=MODEL); a.add_argument("--out", default="out/grpo")
a.add_argument("--n", type=int, default=4000); a.add_argument("--steps", type=int, default=400)
a.add_argument("--prompts", type=int, default=8); a.add_argument("--gens", type=int, default=8)
a.add_argument("--max-new", type=int, default=256); a.add_argument("--seed", type=int, default=0)
a.add_argument("--gen", default="v1", help='v1, v2, 3d, rfq, or "real:<set>@train[+ocr][+tiles]" for a real-style set on disk such as real:gdtgen@train+ocr+tiles')
a.add_argument("--vllm", action="store_true", help="UNTESTED: generate rollouts with vLLM inside the trainer (colocate); all reported runs used transformers generate")
a.add_argument("--vllm-max-len", type=int, default=8192)
a.add_argument("--vllm-sleep", action="store_true")
a.add_argument("--vllm-gpu-util", type=float, default=0.35)
a.add_argument("--save-steps", type=int, default=100)
a.add_argument("--bits", type=int, choices=[8], help="load the base in 8-bit for LoRA (QLoRA-style); default bf16")
a.add_argument("--real", help='real sheets to mix in, e.g. "nist@train" (never a test split)')
a.add_argument("--real-frac", type=float, default=0.1, help="share of the training items that are real sheets")
# Loss options. TRL 1.x already defaults to loss_type="dapo" (token-level normalisation); clip-higher and truncation
# masking are the rest of the DAPO recipe that TRL offers (it has no dynamic sampling). Left unset, TRL's defaults hold.
a.add_argument("--loss-type", help='TRL GRPOConfig.loss_type, e.g. "dapo", "grpo", "dr_grpo"; default: TRL\'s')
a.add_argument("--epsilon-high", type=float, help="upper clip bound (DAPO clip-higher, 0.28 in the paper)")
a.add_argument("--mask-truncated", action="store_true", help="drop completions cut at --max-new from the loss (DAPO)")
c = a.parse_args()
assert not c.real or "@train" in c.real.split("+")[0], "only a @train split may be mixed into training"  # e.g. nist@train+ocr+tiles
loss = {k: v for k, v in dict(loss_type=c.loss_type, epsilon_high=c.epsilon_high).items() if v is not None}
if c.mask_truncated:
    loss["mask_truncated_completions"] = True
m, p = load(c.model, bits=c.bits)
args = GRPOConfig(output_dir=c.out, max_steps=c.steps, per_device_train_batch_size=c.prompts * c.gens // 4 if DEVICE == "cuda" else c.gens,
                  gradient_accumulation_steps=4 if DEVICE == "cuda" else 1, num_generations=c.gens,
                  max_completion_length=c.max_new, learning_rate=1e-5, beta=0.0, temperature=1.0,
                  bf16=DEVICE == "cuda", use_cpu=DEVICE == "cpu", gradient_checkpointing=DEVICE == "cuda",
                  logging_steps=1, save_steps=c.save_steps, save_total_limit=2, report_to="none", seed=c.seed, **loss,
                  **(dict(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=c.vllm_gpu_util,
                          vllm_max_model_length=c.vllm_max_len, vllm_enable_sleep_mode=c.vllm_sleep) if c.vllm else {}))
print(f"loss_type={args.loss_type} epsilon={args.epsilon} epsilon_high={args.epsilon_high} "
      f"mask_truncated_completions={args.mask_truncated_completions} bits={c.bits or 16} real={c.real} real_frac={c.real_frac if c.real else 0}",
      flush=True)
data = dataset("train", c.n, c.gen, c.real, c.real_frac)
print("images per item:", dict(collections.Counter(len(x) for x in data["images"])), flush=True)  # +tiles items: 5
t = GRPOTrainer(model=m, processing_class=p, reward_funcs=[reward_correct, reward_format], args=args,
                train_dataset=data, peft_config=lora())
t.train()
t.save_model(c.out + "/final")
