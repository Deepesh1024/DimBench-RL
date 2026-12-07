#!/usr/bin/env bash
# Generator v2 (drawings2.py) experiments. Evaluation uses vLLM in .venv-serve (created by serve/run_serving.sh);
# training uses the original training venv (.venv).
#
#   bash run_v2.sh baselines              # zero-shot Qwen3-VL 2B / 4B / 8B, plus the v1-trained 2B GRPO model,
#                                         # on v2 test + hard at 256 and 1024 tokens; also 4B / 8B on v1. ~30-60 min
#   SIZES="2B 4B" bash run_v2.sh baselines   # only some sizes (the v1-trained 2B model runs when 2B is included)
#   MODEL=Qwen/Qwen3-VL-4B-Instruct NAME=grpo4b_v2 bash run_v2.sh grpo    # GRPO on v2 train, merge, evaluate
#   bash run_v2.sh rehard                 # re-evaluate all models on v2 hard only (after the hard-split fix)
#
# Env for grpo: MODEL, NAME, STEPS (400), MAXNEW (512), PROMPTS (8), GENS (8), VLLM (0/1: rollouts with vLLM)
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv-serve/bin/python
TRAIN_PY=${TRAIN_PY:-.venv/bin/python}
[ -x "$PY" ] || { echo "missing .venv-serve (run: bash serve/run_serving.sh --quick once)"; exit 1; }

case "${1:-}" in
  baselines)
    for size in ${SIZES:-2B 4B 8B}; do
      tag=base$(echo "$size" | tr 'B' 'b')
      $PY eval_vllm.py --model "Qwen/Qwen3-VL-$size-Instruct" --name "$tag" --gen v2 --max-new 256,1024
      if [ "$size" = 2B ] && [ -f out/grpo_merged/config.json ]; then
        $PY eval_vllm.py --model out/grpo_merged --name grpo2b_v1 --gen v2 --max-new 256,1024
      fi
      if [ "$size" != 2B ]; then
        $PY eval_vllm.py --model "Qwen/Qwen3-VL-$size-Instruct" --name "$tag" --gen v1 --dir results_v1_bigger --max-new 256,1024
      fi
    done
    $PY summarize.py --dir results_v2
    [ -f results_v1_bigger/results.jsonl ] && $PY summarize.py --dir results_v1_bigger || true
    ;;
  grpo)
    : "${MODEL:?set MODEL}" "${NAME:?set NAME}"
    STEPS=${STEPS:-400}; MAXNEW=${MAXNEW:-512}; PROMPTS=${PROMPTS:-8}; GENS=${GENS:-8}
    EXTRA=""; [ "${VLLM:-0}" = 1 ] && EXTRA="--vllm"
    $TRAIN_PY grpo.py --model "$MODEL" --gen v2 --out "out/$NAME" --steps "$STEPS" --max-new "$MAXNEW" \
      --prompts "$PROMPTS" --gens "$GENS" $EXTRA 2>&1 | tee "out/$NAME.train.log"
    $PY serve/merge_lora.py --model "$MODEL" --adapter "out/$NAME/final" --out "out/${NAME}_merged"
    $PY eval_vllm.py --model "out/${NAME}_merged" --name "$NAME" --gen v2 --max-new "$MAXNEW"
    $PY summarize.py --dir results_v2
    ;;
  rehard)
    # Re-evaluate every model on v2 `hard` only, after the hard-split fix (pattern-hole wording, seeded scan noise).
    # Train/test items are unchanged, so their results stand. Overwrites the hard rows and outputs in results_v2.
    if [ ! -f out/grpo_merged/config.json ]; then
      $PY serve/merge_lora.py --model Qwen/Qwen3-VL-2B-Instruct --adapter out/grpo/final --out out/grpo_merged
    fi
    [ -f out/grpo4b_v2_merged/config.json ] || { echo "missing out/grpo4b_v2_merged"; exit 1; }
    for size in ${SIZES:-2B 4B 8B}; do
      $PY eval_vllm.py --model "Qwen/Qwen3-VL-$size-Instruct" --name "base$(echo "$size" | tr 'B' 'b')" --gen v2 \
        --splits hard --max-new 256,1024
    done
    $PY eval_vllm.py --model out/grpo_merged --name grpo2b_v1 --gen v2 --splits hard --max-new 256,1024
    $PY eval_vllm.py --model out/grpo4b_v2_merged --name grpo4b_v2 --gen v2 --splits hard --max-new 512,1024
    $PY summarize.py --dir results_v2
    ;;
  *) echo "usage: bash run_v2.sh baselines | grpo | rehard"; exit 1 ;;
esac
