import argparse
import collections
import os
import time

import torch
from datasets import Image, List
from transformers import TrainerCallback
from trl import GRPOConfig
from common import BF16, DEVICE, FP16, MODEL, dataset, load, lora
from gen_chunk import ChunkedGRPOTrainer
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
a.add_argument("--keep", type=int, default=2, help="checkpoints to keep")
a.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out, if there is one")
a.add_argument("--bits", type=int, choices=[8], help="load the base in 8-bit for LoRA (QLoRA-style); default bf16")
a.add_argument("--real", help='real sheets to mix in, e.g. "nist@train" (never a test split)')
a.add_argument("--real-frac", type=float, default=0.1, help="share of the training items that are real sheets")
# Loss options. TRL 1.x already defaults to loss_type="dapo" (token-level normalisation); clip-higher and truncation
# masking are the rest of the DAPO recipe that TRL offers (it has no dynamic sampling). Left unset, TRL's defaults hold.
a.add_argument("--loss-type", help='TRL GRPOConfig.loss_type, e.g. "dapo", "grpo", "dr_grpo"; default: TRL\'s')
a.add_argument("--epsilon-high", type=float, help="upper clip bound (DAPO clip-higher, 0.28 in the paper)")
a.add_argument("--mask-truncated", action="store_true", help="drop completions cut at --max-new from the loss (DAPO)")
# Memory options for smaller GPUs (24 GB). One optimizer step always sees prompts x gens answers. --accum and --gen-chunk
# keep the loss as it is; --gen-batch changes how the dapo loss is averaged (see below), so prefer --gen-chunk.
a.add_argument("--accum", type=int, default=4, help="gradient accumulation steps; the per-device batch is prompts*gens/accum, "
               "divided by the number of GPUs under torchrun")
a.add_argument("--gen-chunk", type=int, help="answers generated together (gen_chunk.py), joined before the loss is "
               "computed; default all prompts*gens of a step at once")
a.add_argument("--gen-batch", type=int, help="answers generated together (TRL generation_batch_size); default all "
               "prompts*gens of a step at once. --gen-batch 8 with --gens 8 generates one prompt's group at a time")
a.add_argument("--max-hours", type=float, help="save a checkpoint and stop after the first step that ends later than this many "
               "hours after the start (for machines with a session limit); --resume continues")
c = a.parse_args()
T0, WORLD = time.time(), int(os.environ.get("WORLD_SIZE", 1))  # torchrun: TRL shares one step's prompts*gens answers out
assert not c.real or "@train" in c.real.split("+")[0], "only a @train split may be mixed into training"  # e.g. nist@train+ocr+tiles
loss = {k: v for k, v in dict(loss_type=c.loss_type, epsilon_high=c.epsilon_high).items() if v is not None}
if c.mask_truncated:
    loss["mask_truncated_completions"] = True
m, p = load(c.model, bits=c.bits)
assert not (c.vllm and c.gen_chunk), "--gen-chunk is for generation with transformers, not --vllm"
accum = c.accum if DEVICE == "cuda" else 1
per_device = c.prompts * c.gens // (accum * WORLD) if DEVICE == "cuda" else c.gens
assert DEVICE != "cuda" or c.prompts * c.gens % (accum * WORLD) == 0, "prompts*gens must be divisible by --accum x GPUs"
if c.gen_batch:  # same sampling (weights change only at the optimizer step), but TRL's dapo loss is then token-averaged
    # per generation batch and those averages are averaged, instead of one token average over the whole step
    assert c.gen_batch % c.gens == 0 and c.gen_batch % per_device == 0, "--gen-batch must be a multiple of --gens and of the per-device batch"
args = GRPOConfig(output_dir=c.out, max_steps=c.steps, per_device_train_batch_size=per_device,
                  gradient_accumulation_steps=accum, num_generations=c.gens,
                  max_completion_length=c.max_new, learning_rate=1e-5, beta=0.0, temperature=1.0,
                  bf16=BF16, fp16=FP16, use_cpu=DEVICE == "cpu", gradient_checkpointing=DEVICE == "cuda",
                  ddp_find_unused_parameters=False if WORLD > 1 else None,
                  logging_steps=1, save_steps=c.save_steps, save_total_limit=c.keep, report_to="none", seed=c.seed, **loss,
                  **(dict(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=c.vllm_gpu_util,
                          vllm_max_model_length=c.vllm_max_len, vllm_enable_sleep_mode=c.vllm_sleep) if c.vllm else {}),
                  **(dict(generation_batch_size=c.gen_batch) if c.gen_batch else {}))
print(f"loss_type={args.loss_type} epsilon={args.epsilon} epsilon_high={args.epsilon_high} "
      f"mask_truncated_completions={args.mask_truncated_completions} bits={c.bits or 16} real={c.real} real_frac={c.real_frac if c.real else 0} "
      f"per_device={args.per_device_train_batch_size} accum={args.gradient_accumulation_steps} gen_batch={args.generation_batch_size} "
      f"gen_chunk={c.gen_chunk} gpus={WORLD}",
      flush=True)
data = dataset("train", c.n, c.gen, c.real, c.real_frac)
print("images per item:", dict(collections.Counter(len(x) for x in data.cast_column("images", List(Image(decode=False)))["images"])), flush=True)  # +tiles items: 5
t = ChunkedGRPOTrainer(model=m, processing_class=p, reward_funcs=[reward_correct, reward_format], args=args,
                       train_dataset=data, peft_config=lora())
t.gen_chunk = c.gen_chunk


class TimeLimit(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        late = torch.tensor(float(time.time() - T0 > c.max_hours * 3600), device=args.device)
        if WORLD > 1:  # every process has to stop at the same step
            torch.distributed.all_reduce(late, op=torch.distributed.ReduceOp.MAX)
        if late.item() and state.global_step < state.max_steps:
            control.should_save = control.should_training_stop = True


if c.max_hours:
    t.add_callback(TimeLimit())
last = None
if c.resume:
    from transformers.trainer_utils import get_last_checkpoint
    last = get_last_checkpoint(c.out) if os.path.isdir(c.out) else None
    print("resume from:", last, flush=True)
t.train(resume_from_checkpoint=last)
if t.state.global_step >= c.steps:
    t.save_model(c.out + "/final")
else:
    print(f"stopped at step {t.state.global_step} of {c.steps} after {c.max_hours} h; continue with --resume", flush=True)
if DEVICE == "cuda":
    print(f"peak GPU memory (PyTorch): {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated, "
          f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved", flush=True)
