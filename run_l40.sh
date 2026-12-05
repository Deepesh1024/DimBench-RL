#!/usr/bin/env bash
# bash run_l40.sh baseline   -> the untrained model's score. Look at it before training.
# bash run_l40.sh grpo       -> train with GRPO, then score
# bash run_l40.sh dpo        -> build preference pairs, train with DPO, then score
set -euo pipefail
case "${1:-}" in
  baseline) python evaluate.py --name base ;;
  grpo) python grpo.py; python evaluate.py --name grpo --adapter out/grpo/final ;;
  dpo)  python make_pairs.py; python dpo.py; python evaluate.py --name dpo --adapter out/dpo/final ;;
  *) echo "usage: bash run_l40.sh baseline|grpo|dpo"; exit 1 ;;
esac
