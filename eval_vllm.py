"""Fast offline evaluation with vLLM (batched, greedy). Runs in the serving venv (.venv-serve).

Same prompt, image and scoring as evaluate.py, but 10-50x faster, so larger models and longer token
budgets are cheap to test. For a LoRA model, merge it first (serve/merge_lora.py) and pass the merged path.

  python eval_vllm.py --model Qwen/Qwen3-VL-8B-Instruct --name base8b --gen v2 --max-new 256,1024
  python eval_vllm.py --model out/grpo_merged --name grpo2b_v1 --gen v2

Writes one summary row per split to <dir>/results.jsonl and every output to <dir>/outputs_<name>_<split>.jsonl.
"""
import argparse, base64, collections, io, json, os, time

from scoring import answered, item_score, wilson

a = argparse.ArgumentParser()
a.add_argument("--model", required=True)
a.add_argument("--name", required=True)
a.add_argument("--gen", default="v2", choices=["v1", "v2", "3d", "rfq", "real"])
a.add_argument("--splits", default="test,hard")
a.add_argument("--n", type=int, default=500)
a.add_argument("--max-new", default="1024", help="one or more token budgets, e.g. 256,1024")
a.add_argument("--dir", default="results_v2")
a.add_argument("--gpu-util", type=float, default=0.85)
a.add_argument("--dtype", default="bfloat16", help="float16 only for GPUs without bf16, such as Kaggle's T4 (dry runs)")
a.add_argument("--max-len", type=int, default=0, help="prompt budget in tokens; default 4096, or 8192 for +tiles splits")
c = a.parse_args()

from vllm import LLM, SamplingParams  # noqa: E402

if c.gen == "v1":
    from drawings import make
    group = lambda e: e["kind"]
elif c.gen == "3d":
    from dimbench3d.disk import make
    group = lambda e: e["group"]
elif c.gen == "rfq":
    from dimbench_rfq.disk import make
    group = lambda e: e["group"]
elif c.gen == "real":  # real drawings; --splits names the set(s) under real/, e.g. oshw
    from dimbench_rfq.real import count, make
    group = lambda e: e["group"]
else:
    from drawings2 import make
    group = lambda e: e["group"]

budgets = [int(x) for x in c.max_new.split(",")]
n_img = 5 if any("+tiles" in s for s in c.splits.split(",")) else 1  # +tiles: the sheet and its four quarters
llm = LLM(model=c.model, dtype=c.dtype, max_model_len=(c.max_len or (8192 if n_img > 1 else 4096)) + max(budgets),
          gpu_memory_utilization=c.gpu_util, limit_mm_per_prompt={"image": n_img}, seed=0)
d = llm.get_default_sampling_params()  # keeps the model's own repetition_penalty, as transformers' generate does
os.makedirs(c.dir, exist_ok=True)


def url(img):
    b = io.BytesIO()
    img.save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


for mx, split in [(m, s) for m in budgets for s in c.splits.split(",")]:
    sp = SamplingParams(temperature=0.0, max_tokens=mx, repetition_penalty=d.repetition_penalty, seed=0)
    name = f"{c.name}_tok{mx}"
    items = [make(split, i) for i in range(min(c.n, count(split)) if c.gen == "real" else c.n)]
    convs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(im)}}
                                           for im in e.get("images", [e["image"]])]
               + [{"type": "text", "text": e["question"]}]}] for e in items]
    t0 = time.time()
    outs = llm.chat(convs, sp, use_tqdm=False)
    wall = time.time() - t0
    rows = []
    for e, o in zip(items, outs):
        g = o.outputs[0]
        sc = item_score(g.text, e)
        rows.append(dict(kind=e["kind"], group=group(e), answer=e["answer"], tol=e.get("tol", 0.0051), scorer=e.get("scorer"), ignore=e.get("ignore"), sheet=e.get("sheet"),
                         score=round(sc, 4), ok=sc >= 0.999, answered=answered(g.text, e),
                         text=g.text, tokens=len(g.token_ids), finish=g.finish_reason))
    with open(os.path.join(c.dir, f"outputs_{name}_{split}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by_kind, by_group = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r["score"])
        by_group[r["group"]].append(r["score"])
    k = sum(r["ok"] for r in rows)
    res = dict(name=name, model=c.model, gen=c.gen, split=split, n=len(rows), max_new=mx,
               accuracy=round(k / len(rows), 3), ci95=wilson(k, len(rows)),
               mean_score=round(sum(r["score"] for r in rows) / len(rows), 3),
               answered=round(sum(r["answered"] for r in rows) / len(rows), 3),
               truncated=round(sum(r["finish"] == "length" for r in rows) / len(rows), 3),
               mean_tokens=round(sum(r["tokens"] for r in rows) / len(rows), 1), wall_s=round(wall, 1),
               by_group={g: round(sum(v) / len(v), 3) for g, v in sorted(by_group.items())},
               by_kind={g: round(sum(v) / len(v), 3) for g, v in sorted(by_kind.items())})
    print(json.dumps(res), flush=True)
    with open(os.path.join(c.dir, "results.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
