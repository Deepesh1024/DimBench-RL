"""GRPO rollouts in smaller groups, for GPUs that cannot generate a whole step's answers at once.

TRL generates all prompts x gens answers of a step in one model.generate call, and that call sets the memory peak.
ChunkedGRPOTrainer splits only that call, --gen-chunk answers at a time, and hands TRL the joined list. Rewards,
advantages and the loss are then computed on the whole step exactly as without it. (TRL's own generation_batch_size,
--gen-batch, splits earlier: the dapo loss is then averaged per generation batch instead of over the whole step.)
Answers are sampled independently, so only the order in which random numbers are drawn changes.

Written against TRL 1.19.0 (_generate_single_turn) and Qwen-VL's inputs; anything it does not know raises an error.
"""
import torch
from trl import GRPOTrainer


def chunk_fields(fields, images, a, b):
    """The image inputs of prompts a..b-1. images holds one list of images per prompt. pixel_values has one row per
    patch and image_grid_thw one row per image, both concatenated over all prompts; the rest is one list per prompt."""
    if not fields:
        return fields
    n_images = [len(x or []) for x in images]
    i, j = sum(n_images[:a]), sum(n_images[:b])
    patches = torch.as_tensor(fields["image_grid_thw"]).prod(dim=1).tolist()
    assert len(patches) == sum(n_images) and sum(patches) == len(fields["pixel_values"]), "images and patches disagree"
    out = {}
    for k, v in fields.items():
        if k == "image_grid_thw":
            out[k] = v[i:j]
        elif k == "pixel_values":
            out[k] = v[sum(patches[:i]):sum(patches[:j])]
        elif k in ("mm_token_type_ids", "token_type_ids") and len(v) == len(images):
            out[k] = v[a:b]
        else:
            raise ValueError(f"--gen-chunk does not know how to split the model input {k!r}")
    return out


class ChunkedGRPOTrainer(GRPOTrainer):
    gen_chunk = None  # answers generated together; None: all of them, as in TRL

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, *args, **kw):
        n, size = len(prompt_ids), self.gen_chunk or len(prompt_ids)
        if self.use_vllm or n <= size:
            return super()._generate_single_turn(prompt_ids, images, multimodal_fields, num_generations, *args, **kw)
        answers = []
        for a in range(0, n, size):
            b = min(a + size, n)
            ids, logprobs, mask = super()._generate_single_turn(
                prompt_ids[a:b], images[a:b] if images else images, chunk_fields(multimodal_fields, images, a, b),
                num_generations, *args, **kw)
            assert logprobs is None and mask is None, "--gen-chunk is for generation with transformers only"
            answers += ids
        assert len(answers) == n
        return answers, None, None
