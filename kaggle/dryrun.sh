#!/usr/bin/env bash
# Dry run of the 8B GD&T pipeline (PREREG_GDT.md) on Kaggle's free T4s, with Qwen3-VL-2B and a handful of sheets.
#
# It runs every stage of the real run, in the same order, with the same scripts and flags: OCR of the generated
# sheets, SFT warm start, LoRA merge, DAPO-style RL (with a checkpoint and a resume), second merge, vLLM evaluation of
# the base and the trained model, and the paired comparison. It checks the glue between the stages. It does not check
# the 8B's memory or speed (measured on the L40S on 13-14 Dec) or accuracy: 2-3 steps on 8 sheets teach nothing, so
# the scores it prints mean nothing.
#
# Differences from the real run, so a 2B fits on a 15 GB T4: fp16 instead of bf16 (the T4 has no bf16; common.py
# switches by itself), RL with 1 prompt x 4 answers instead of 2 x 4, SFT batch 4 instead of 8, and 256 answer tokens
# instead of 2048.
#
#   bash dryrun.sh                         # Kaggle: GPU T4 x2, Internet on; roughly 30-60 minutes
#   MAXNEW=512 PROMPTS=2 bash dryrun.sh    # settings are environment variables (see below)
#
# Logs, timings, peak GPU memory and eval outputs go to $OUT (default /kaggle/working/dryrun); weights stay in $W.
set -uo pipefail

SRC=$(cd "$(dirname "$0")" && pwd)
W=${W:-/tmp/dimbench}               # venvs and weights, kept out of /kaggle/working (20 GB limit)
OUT=${OUT:-/kaggle/working/dryrun}
MODEL=${MODEL:-Qwen/Qwen3-VL-2B-Instruct}
NS=${NS:-8}; NR=${NR:-8}; NT=${NT:-4}   # sheets for SFT, for RL, and per eval split (make_bundle.py ships these)
MAXNEW=${MAXNEW:-256}; PROMPTS=${PROMPTS:-1}; BATCH=${BATCH:-4}
export HF_HOME=${HF_HOME:-/tmp/hf} PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}   # one GPU, as on the L40S (two would make Trainer use DataParallel)
export UV_TORCH_BACKEND=${UV_TORCH_BACKEND:-auto}        # uv picks the PyTorch build that matches the GPU driver

mkdir -p "$W" "$OUT"
cp -r "$SRC"/. "$W"/ && chmod -R u+w "$W"   # Kaggle inputs are read-only
cd "$W"
TR=.venv/bin/python; OC=.venv-ocr/bin/python; SV=.venv-serve/bin/python

lines=()   # one status line per step (plain array: works in bash 3 as well)
run() {  # run <name> <command...>: log to $OUT/<name>.log, record time and peak GPU memory
  local name=$1 mp="" rc t0=$SECONDS mem="$OUT/mem_$1.csv" peak line; shift
  echo; echo "=== $(date +%T) $name: $*"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$mem" 2>/dev/null & mp=$!
  fi
  "$@" 2>&1 | tee "$OUT/$name.log"; rc=${PIPESTATUS[0]}
  [ -n "$mp" ] && kill "$mp" 2>/dev/null
  peak=$(sort -n "$mem" 2>/dev/null | tail -1)
  line=$(printf '%-11s %s   %s s   peak GPU %s MiB' "$name" "$([ "$rc" = 0 ] && echo ok || echo "FAILED (exit $rc)")" \
         "$((SECONDS - t0))" "${peak:-?}")
  lines+=("$line"); echo "--- $line"
  return "$rc"
}
summary() {
  echo; echo "=== summary ($MODEL, NS=$NS NR=$NR NT=$NT MAXNEW=$MAXNEW PROMPTS=$PROMPTS BATCH=$BATCH)"
  printf '%s\n' "${lines[@]}" | tee "$OUT/summary.txt"
  [ -d results_dry ] && cp -r results_dry "$OUT"/
  for d in out/sft_dry out/dapo_dry; do  # training curves, not weights
    f=$(ls -d "$d"/checkpoint-*/trainer_state.json 2>/dev/null | tail -1); [ -n "$f" ] && cp "$f" "$OUT/$(basename "$d")_trainer_state.json"
  done
  if grep -q FAILED "$OUT/summary.txt"; then echo "DRY RUN: SOME STEPS FAILED (see the logs above and in $OUT)"
  else echo "DRY RUN PASSED"; fi | tee -a "$OUT/summary.txt"
}
need() { run "$@" || { echo "stopping: the later steps need '$1'"; summary; exit 1; }; }

need machine bash -c 'nvidia-smi; df -h /tmp /kaggle/working 2>/dev/null; echo "cpus: $(nproc)"; free -g | head -2'

need venvs bash -c "set -e
  command -v uv >/dev/null || pip install -q uv
  uv venv -q -p 3.12 .venv      && uv pip install -q -p $TR -r requirements.txt
  uv venv -q -p 3.12 .venv-ocr  && uv pip install -q -p $OC rapidocr_onnxruntime==1.4.4
  uv venv -q -p 3.12 .venv-serve && uv pip install -q -p $SV vllm==0.34.0 peft"

need versions bash -c "set -e
  $TR -c 'import torch, transformers, trl, peft; print(\"train:\", torch.__version__, \"cuda\", torch.version.cuda, \"transformers\", transformers.__version__, \"trl\", trl.__version__, \"peft\", peft.__version__); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'
  $TR -c 'import common; print(\"training dtype:\", common.DTYPE)'
  $SV -c 'import vllm, torch, transformers; print(\"serve: vllm\", vllm.__version__, \"torch\", torch.__version__, \"transformers\", transformers.__version__)'"
DT=$($TR -c 'import torch; print("bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16")')

# 1. OCR of the generated sheets (the real run does all 3,200; the bundle ships only the ones read here)
need ocr $OC ocr_sheets.py gdtgen
need ocr_check bash -c 'p=$(ls real/gdtgen/png | wc -l); o=$(ls real/gdtgen/ocr | wc -l); echo "png $p, ocr $o"; [ "$p" = "$o" ]'

# 2. SFT warm start, then merge (PREREG_GDT.md: --offset 1000 --n 2000 --steps 300)
need sft $TR sft.py --model "$MODEL" --gen real:gdtgen@train+ocr+tiles --offset 1000 --n "$NS" \
  --real nist@train+ocr+tiles --real-frac 0.1 --steps 2 --batch "$BATCH" --out out/sft_dry
need merge_sft $SV serve/merge_lora.py --model "$MODEL" --adapter out/sft_dry/final --out out/sft_dry_merged

# 3. RL from the merged SFT weights: 2 steps with a checkpoint each step, then 1 more step resumed from checkpoint-2
RL=(grpo.py --model out/sft_dry_merged --gen real:gdtgen@train+ocr+tiles --n "$NR" --real nist@train+ocr+tiles
    --real-frac 0.1 --prompts "$PROMPTS" --gens 4 --max-new "$MAXNEW" --loss-type dapo --epsilon-high 0.28 --seed 0
    --save-steps 1 --out out/dapo_dry)
need rl $TR "${RL[@]}" --steps 2
need rl_resume bash -c "set -o pipefail; $TR ${RL[*]} --steps 3 --resume 2>&1 | tee out/resume.log &&
  grep 'resume from: out/dapo_dry/checkpoint-2' out/resume.log"
need merge_rl $SV serve/merge_lora.py --model out/sft_dry_merged --adapter out/dapo_dry/final --out out/dapo_dry_merged

# 4. Evaluation with vLLM on the registered splits, then the registered paired test (T1) on the dry-run outputs
EV=(eval_vllm.py --gen real --splits nist@test+ocr+tiles,nist@test,gdtgen@test+ocr+tiles --n "$NT" --dir results_dry
    --max-new "$MAXNEW" --dtype "$DT")
run eval_base $SV "${EV[@]}" --model "$MODEL" --name base && b=1 || b=0
run eval_rl $SV "${EV[@]}" --model out/dapo_dry_merged --name dapo && r=1 || r=0
[ $b = 1 ] && [ $r = 1 ] && run compare $TR compare.py --dir results_dry --a "dapo_tok$MAXNEW" --b "base_tok$MAXNEW" \
  --split nist@test+ocr+tiles --perms 1000
summary
