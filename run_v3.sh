#!/usr/bin/env bash
# DimBench-RFQ run 3: GRPO on generator v3 (PREREG_V3.md). Written for one 48 GB GPU; outrfq3/ is built beforehand.
# On a 24 GB GPU (RTX 4090): GPU_UTIL=0.92 for the evals and TRAIN_EXTRA="--gen-chunk 16" (or 8) for training. It only
# generates a step's 32 answers in smaller groups; the loss is unchanged (see the hardware note in PREREG_V3.md).
#
#   bash run_v3.sh setup       # venvs, weights, run 2 test/hard splits from Hugging Face
#   bash run_v3.sh trial       # 20 eval items and 20 training steps: prints the time per step
#   bash run_v3.sh baselines   # untrained 4B, 8B and run 2 on the v3 test split
#   bash run_v3.sh train       # GRPO; run it again after an interruption and it continues from the last checkpoint
#   bash run_v3.sh evaluate    # step 400 and the final step on every split
#   bash run_v3.sh all
set -euo pipefail
cd "$(dirname "$0")"
BASE=Qwen/Qwen3-VL-4B-Instruct; RUN2=deep1024/dimbench-rfq-qwen3-vl-4b-grpo; NAME=grpo4b_rfq3
STEPS=${STEPS:-1000}; PY=.venv-serve/bin/python; TR=.venv/bin/python; GPU_UTIL=${GPU_UTIL:-0.85}
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false

evals() {  # model name tokens
  DBRFQ_DIR=outrfq3 $PY eval_vllm.py --model "$1" --name "$2" --gen rfq --splits test --max-new "$3" --dir results_rfq3 --gpu-util $GPU_UTIL
}
setup() {
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -x $TR ] || { uv venv -q -p 3.12 .venv; uv pip install -q -p $TR -r requirements.txt; }
  [ -x $PY ] || { uv venv -q -p 3.12 .venv-serve; uv pip install -q -p $PY vllm==0.34.0 peft; }
  $TR -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.__version__)'
  [ -d outrfq2/hard ] || $TR - <<'P'
import json, os
from datasets import Image, load_dataset
for split in ("test", "hard"):
    d = f"outrfq2/{split}"; os.makedirs(d + "/img", exist_ok=True)
    rows = load_dataset("deep1024/dimbench-rfq", "rfq2", split=split).cast_column("image", Image(decode=False))
    with open(d + "/items_0.jsonl", "w") as f:
        for x in rows:
            p = f"img/{x['id']:06d}.png"
            open(f"{d}/{p}", "wb").write(x["image"]["bytes"])
            f.write(json.dumps(dict(x, image=p)) + "\n")
    print(split, len(rows))
P
}
train() {  # $1 steps, $2 out
  mkdir -p out
  DBRFQ_DIR=outrfq3 $TR grpo.py --model $BASE --gen rfq --n 4000 --out "$2" --steps "$1" --max-new 512 --prompts 4 --gens 8 \
    --save-steps "${SAVE:-100}" --keep 10 --resume ${TRAIN_EXTRA:-} 2>&1 | tee -a "$2.train.log"
}
trial() {
  DBRFQ_DIR=outrfq3 $PY eval_vllm.py --model $BASE --name trial --gen rfq --splits test --n 20 --max-new 512 --dir out/trial_eval --gpu-util $GPU_UTIL
  SAVE=1000 train 20 out/trial_rfq3
}
baselines() {
  evals $BASE base4b 1024; evals Qwen/Qwen3-VL-8B-Instruct base8b 1024; evals $RUN2 grpo4b_rfq2 512
}
evaluate() {
  for ck in checkpoint-400:_s400 final:; do
    a=out/$NAME/${ck%%:*}; n=$NAME${ck##*:}; m=out/${n}_merged
    [ -f "$m/config.json" ] || $PY serve/merge_lora.py --model $BASE --adapter "$a" --out "$m"
    evals "$m" "$n" 512
    DBRFQ_DIR=outrfq2 $PY eval_vllm.py --model "$m" --name "$n" --gen rfq --splits test,hard --max-new 512 --dir results_rfq2 --gpu-util $GPU_UTIL
    $PY eval_vllm.py --model "$m" --name "$n" --gen real --splits oshw --max-new 512 --dir results_real2 --gpu-util $GPU_UTIL
    $PY eval_vllm.py --model "$m" --name "$n" --gen real --splits oshw2 --max-new 512 --dir results_oshw2 --gpu-util $GPU_UTIL
  done
  $PY summarize.py --dir results_rfq3
}
case "${1:-}" in
  setup|trial|baselines|evaluate) "$1" ;;
  train) train "$STEPS" out/$NAME ;;
  all) setup; trial; baselines; train "$STEPS" out/$NAME; evaluate; touch out/DONE ;;
  *) sed -n 2,11p "$0"; exit 1 ;;
esac
