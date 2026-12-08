import argparse
from trl import GRPOConfig, GRPOTrainer
from common import DEVICE, MODEL, dataset, load, lora
from scoring import reward_correct, reward_format

a = argparse.ArgumentParser()
a.add_argument("--model", default=MODEL); a.add_argument("--out", default="out/grpo")
a.add_argument("--n", type=int, default=4000); a.add_argument("--steps", type=int, default=400)
a.add_argument("--prompts", type=int, default=8); a.add_argument("--gens", type=int, default=8)
a.add_argument("--max-new", type=int, default=256); a.add_argument("--seed", type=int, default=0)
a.add_argument("--gen", default="v1", choices=["v1", "v2", "3d", "rfq"])
a.add_argument("--vllm", action="store_true", help="UNTESTED: generate rollouts with vLLM inside the trainer (colocate); all reported runs used transformers generate")
a.add_argument("--vllm-max-len", type=int, default=8192)
a.add_argument("--vllm-sleep", action="store_true")
a.add_argument("--vllm-gpu-util", type=float, default=0.35)
a.add_argument("--save-steps", type=int, default=100)
c = a.parse_args()
m, p = load(c.model)
args = GRPOConfig(output_dir=c.out, max_steps=c.steps, per_device_train_batch_size=c.prompts * c.gens // 4 if DEVICE == "cuda" else c.gens,
                  gradient_accumulation_steps=4 if DEVICE == "cuda" else 1, num_generations=c.gens,
                  max_completion_length=c.max_new, learning_rate=1e-5, beta=0.0, temperature=1.0,
                  bf16=DEVICE == "cuda", use_cpu=DEVICE == "cpu", gradient_checkpointing=DEVICE == "cuda",
                  logging_steps=1, save_steps=c.save_steps, save_total_limit=2, report_to="none", seed=c.seed,
                  **(dict(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=c.vllm_gpu_util,
                          vllm_max_model_length=c.vllm_max_len, vllm_enable_sleep_mode=c.vllm_sleep) if c.vllm else {}))
t = GRPOTrainer(model=m, processing_class=p, reward_funcs=[reward_correct, reward_format], args=args,
                train_dataset=dataset("train", c.n, c.gen), peft_config=lora())
t.train()
t.save_model(c.out + "/final")
