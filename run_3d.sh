#!/usr/bin/env bash
# DimBench-3D experiments. Same venvs as run_v2.sh: evaluation in .venv-serve (vLLM), training in .venv,
# plus .venv-cad (CadQuery) only for generating the data.
#
#   bash run_3d.sh data                   # CadQuery venv + 4000 train, 500 test, 500 hard items in out3d/ (~5-10 min)
#   bash run_3d.sh smoke                  # 20 items through vLLM and 2 GRPO steps on the 2B: checks the pipeline (~5 min)
#   bash run_3d.sh baselines              # zero-shot Qwen3-VL 2B / 4B / 8B on test + hard at 1024 tokens
#   MODEL=Qwen/Qwen3-VL-4B-Instruct NAME=grpo4b_3d bash run_3d.sh grpo   # GRPO on 3D train, merge, evaluate
#
# Env: SIZES (2B 4B 8B), WORKERS (8), NTRAIN (4000), NEVAL (500); for grpo: STEPS (400), MAXNEW (512), PROMPTS, GENS
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv-serve/bin/python
TRAIN_PY=${TRAIN_PY:-.venv/bin/python}
CAD_PY=.venv-cad/bin/python
WORKERS=${WORKERS:-8}; NTRAIN=${NTRAIN:-4000}; NEVAL=${NEVAL:-500}
need_eval() { [ -x "$PY" ] || { echo "missing .venv-serve (run: bash serve/run_serving.sh --quick once)"; exit 1; }; }
need_data() { [ -d out3d/test ] || { echo "no out3d/: run 'bash run_3d.sh data' first"; exit 1; }; }

case "${1:-}" in
  data)
    if [ ! -x "$CAD_PY" ]; then
      python3 -m venv .venv-cad
      .venv-cad/bin/pip install -q --upgrade pip
      .venv-cad/bin/pip install -q cadquery matplotlib pillow numpy
    fi
    $CAD_PY make_3d.py --split train --n "$NTRAIN" --workers "$WORKERS"
    $CAD_PY make_3d.py --split test --n "$NEVAL" --workers "$WORKERS"
    $CAD_PY make_3d.py --split hard --n "$NEVAL" --workers "$WORKERS"
    ;;
  smoke)
    need_eval; need_data
    $PY eval_vllm.py --model Qwen/Qwen3-VL-2B-Instruct --name smoke2b --gen 3d --n 20 --max-new 512 --dir results_3d_smoke
    $TRAIN_PY grpo.py --model Qwen/Qwen3-VL-2B-Instruct --gen 3d --n 64 --steps 2 --max-new 256 --prompts 4 --gens 4 \
      --save-steps 1000 --out out/smoke3d
    echo "smoke OK: vLLM eval and 2 GRPO steps ran on DimBench-3D"
    ;;
  baselines)
    need_eval; need_data
    for size in ${SIZES:-2B 4B 8B}; do
      $PY eval_vllm.py --model "Qwen/Qwen3-VL-$size-Instruct" --name "base$(echo "$size" | tr 'B' 'b')" --gen 3d \
        --n "$NEVAL" --max-new 1024 --dir results_3d
    done
    $PY summarize.py --dir results_3d
    ;;
  grpo)
    need_eval; need_data
    : "${MODEL:?set MODEL}" "${NAME:?set NAME}"
    STEPS=${STEPS:-400}; MAXNEW=${MAXNEW:-512}; PROMPTS=${PROMPTS:-8}; GENS=${GENS:-8}
    mkdir -p out
    $TRAIN_PY grpo.py --model "$MODEL" --gen 3d --n "$NTRAIN" --out "out/$NAME" --steps "$STEPS" --max-new "$MAXNEW" \
      --prompts "$PROMPTS" --gens "$GENS" ${EXTRA:-} 2>&1 | tee "out/$NAME.train.log"
    $PY serve/merge_lora.py --model "$MODEL" --adapter "out/$NAME/final" --out "out/${NAME}_merged"
    $PY eval_vllm.py --model "out/${NAME}_merged" --name "$NAME" --gen 3d --n "$NEVAL" --max-new "$MAXNEW" --dir results_3d
    $PY summarize.py --dir results_3d
    ;;
  *) echo "usage: bash run_3d.sh data | smoke | baselines | grpo"; exit 1 ;;
esac
