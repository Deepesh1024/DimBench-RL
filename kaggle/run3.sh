#!/usr/bin/env bash
# Run 3 (PREREG_V3.md) on Kaggle's free 2x T4, in sessions that stop by themselves before Kaggle's 12-hour limit.
#
#   bash kaggle/run3.sh     # in a notebook with "GPU T4 x2" and Internet on
#
# The v3 training sheets come from Hugging Face; they use fonts that Linux machines lack, so they are not redrawn here.
# From the second session on, add the previous session's output as an input: training continues from the newest checkpoint
# under /kaggle/input. Each session stops with a checkpoint after MAX_HOURS. One optimizer step is the pre-registered one,
# 4 prompts x 8 answers: TRL gives each GPU 16 of the 32 answers.
set -euo pipefail
cd "$(dirname "$0")/.."
T0=$(date +%s); INPUT=${INPUT:-/kaggle/input}; OUT=${OUT:-/kaggle/working}; NAME=grpo4b_rfq3
ORIGINAL=13b30fbbe2946156c951c92e43ef4812e3bd6c58b0aaeb213fca9f8c22a514ec  # outrfq3/train as drawn on 20 Dec 2026
export PATH="$HOME/.local/bin:$PATH" TOKENIZERS_PARALLELISM=false MPLBACKEND=agg HF_HOME=${HF_HOME:-/tmp/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2

nvidia-smi -L; [ "$(nvidia-smi -L | wc -l)" = 2 ] || { echo "this needs GPU T4 x2"; exit 1; }
curl -fsSL --retry 5 -o /tmp/outrfq3.tar https://huggingface.co/datasets/deep1024/dimbench-rfq/resolve/main/rfq3/outrfq3.tar
rm -rf outrfq3; tar -xf /tmp/outrfq3.tar; rm /tmp/outrfq3.tar
sum=$(cd outrfq3/train && find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
echo "sheets: $(ls outrfq3/train/img | wc -l), sha256 of the file list $sum"
[ "$sum" = "$ORIGINAL" ] || { echo "these are not the original run 3 sheets"; exit 1; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x .venv/bin/python ] || { uv venv -q -p 3.12 .venv; uv pip install -q -p .venv/bin/python -r requirements.txt; }

# the newest checkpoint of an earlier session, plus step 400, which PREREG_V3.md evaluates
o=$OUT/out/$NAME; mkdir -p "$o"
mkdir -p "$INPUT" 2>/dev/null || true
last=$(find -L "$INPUT" -type d -path "*$NAME/checkpoint-*" | awk -F'checkpoint-' '{print $NF"\t"$0}' | sort -n | tail -1 | cut -f2)
if [ -n "$last" ]; then
  cp -r "$last" "$o/"; prev=$(dirname "$last")
  if [ -d "$prev/checkpoint-400" ] && [ ! -d "$o/checkpoint-400" ]; then cp -r "$prev/checkpoint-400" "$o/"; fi
  if [ -f "$prev.train.log" ]; then cp "$prev.train.log" "$o.train.log"; fi
fi
echo "earlier checkpoint: ${last:-none}"
left=$(awk -v m="${MAX_HOURS:-11}" -v s=$(($(date +%s) - T0)) 'BEGIN {print m - s / 3600}')
DBRFQ_DIR=outrfq3 .venv/bin/torchrun --standalone --nproc_per_node 2 -- grpo.py --model Qwen/Qwen3-VL-4B-Instruct --gen rfq \
  --n "${N:-4000}" --out "$o" --steps "${STEPS:-1000}" --max-new 512 --prompts 4 --gens 8 --accum 4 --gen-chunk 8 \
  --save-steps "${SAVE:-50}" --keep 30 --resume --max-hours "$left" 2>&1 | tee -a "$o.train.log"
ls "$o"; free -g | sed -n 2p
