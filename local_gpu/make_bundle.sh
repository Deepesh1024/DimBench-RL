#!/usr/bin/env bash
# Pack what run_v3.sh needs (code, the v3 data, the real sets and run 2's results) for a GPU machine you run yourself.
#
#   bash local_gpu/make_bundle.sh          # -> local_gpu/dist/dimbench-v3.tar.gz (about 0.9 GB)
#
# On the GPU machine (Linux, or WSL2 on Windows, with a recent NVIDIA driver):
#   mkdir -p ~/dimbench && tar -xzf dimbench-v3.tar.gz -C ~/dimbench && cd ~/dimbench
#   bash run_v3.sh setup                   # uv, two venvs, run 2's test/hard splits from Hugging Face
#   GPU_UTIL=0.92 TRAIN_EXTRA="--gen-chunk 16" bash run_v3.sh trial   # 24 GB; 20 eval items + 20 training steps; prints time per step and peak memory
# On 24 GB, see the header of run_v3.sh before the full run.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d outrfq3/train ] && [ -d outrfq3/test ] || { echo "outrfq3/ is missing: build it with dimbench_rfq/v3.py first"; exit 1; }
mkdir -p local_gpu/dist
COPYFILE_DISABLE=1 tar -czf local_gpu/dist/dimbench-v3.tar.gz \
  --exclude='__pycache__' --exclude='._*' --exclude='.DS_Store' \
  ./*.py ./*.sh requirements.txt PREREG_V3.md dimbench_rfq serve outrfq3 real/oshw real/oshw2 \
  results_rfq2 results_real2 results_oshw2
ls -lh local_gpu/dist/dimbench-v3.tar.gz
