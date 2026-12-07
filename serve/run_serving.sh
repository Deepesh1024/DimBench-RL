#!/usr/bin/env bash
# Serve the GRPO model with vLLM, run the parity check and the load test, write results_serving/summary.md,
# then shut the server down (also on error or Ctrl-C).
#
#   bash serve/run_serving.sh            # full run (~15-30 min after installs)
#   bash serve/run_serving.sh --quick    # smoke test: 20 parity drawings per split, two small load levels
#
# Env: ADAPTER (default out/grpo/final), PORT (8100), GPU_UTIL (0.85), USD_PER_HOUR (price for $/1k drawings,
#      default 0 = omit), DATABASE_URL (optional Postgres/Neon; otherwise results_serving/requests.sqlite).
# The server listens on 127.0.0.1 only. Nothing is exposed outside this machine.
set -euo pipefail
cd "$(dirname "$0")/.."

ADAPTER=${ADAPTER:-out/grpo/final}
MERGED=${MERGED:-out/grpo_merged}
PORT=${PORT:-8100}
GPU_UTIL=${GPU_UTIL:-0.85}
USD_PER_HOUR=${USD_PER_HOUR:-0}
PY=.venv-serve/bin/python
mkdir -p results_serving

if [ "${1:-}" = "--quick" ]; then
  PARITY_ARGS="--n 20"; LOAD_ARGS="--levels 1,8 --min-requests 8 --max-requests 16"
else
  PARITY_ARGS=""; LOAD_ARGS=""
fi

# 1. serving venv, separate from the training venv so vLLM's torch pin cannot break training
if [ ! -x .venv-serve/bin/vllm ]; then
  if command -v uv >/dev/null; then
    uv venv -p 3.11 .venv-serve
    uv pip install -p $PY vllm peft "psycopg[binary]"
  else
    python3 -m venv .venv-serve
    $PY -m pip install -q vllm peft "psycopg[binary]"
  fi
fi

# 2. merge the adapter once
[ -f "$ADAPTER/adapter_config.json" ] || { echo "no adapter at $ADAPTER (run: bash run_l40.sh grpo)"; exit 1; }
[ -f "$MERGED/config.json" ] || $PY serve/merge_lora.py --adapter "$ADAPTER" --out "$MERGED"

{ echo "date: $(date -u +%FT%TZ)"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
  echo "vllm: $($PY -c 'import vllm; print(vllm.__version__)')  torch: $($PY -c 'import torch; print(torch.__version__)')"
  echo "model: $($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_model_name_or_path"])' "$ADAPTER/adapter_config.json") + $ADAPTER (merged), bf16, gpu_memory_utilization=$GPU_UTIL"
} > results_serving/env.txt
cat results_serving/env.txt

# 3. start the server, and make sure it is stopped however this script ends
if (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then
  echo "port $PORT is already in use by another process; pick a free one, e.g. PORT=8101 bash serve/run_serving.sh"; exit 1
fi
.venv-serve/bin/vllm serve "$MERGED" --served-model-name dimbench-grpo \
  --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization "$GPU_UTIL" --limit-mm-per-prompt '{"image": 1}' --seed 0 \
  > results_serving/server.log 2>&1 &
SERVER=$!
stop_server() {
  echo "stopping vLLM (pid $SERVER)"
  kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true
  pkill -f "vllm serve $MERGED" 2>/dev/null || true
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1 | sed 's/^/GPU memory after shutdown: /'
}
trap stop_server EXIT

echo "waiting for the server (log: results_serving/server.log)"
for i in $(seq 1 180); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q dimbench-grpo && break
  kill -0 $SERVER 2>/dev/null || { echo "server exited:"; tail -40 results_serving/server.log; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q dimbench-grpo || { echo "server not up after 15 min"; tail -40 results_serving/server.log; exit 1; }

# 4. benchmark
export SERVE_URL="http://127.0.0.1:$PORT/v1"
$PY serve/bench.py parity $PARITY_ARGS
$PY serve/bench.py load $LOAD_ARGS --usd-per-hour "$USD_PER_HOUR"
$PY serve/bench.py report --usd-per-hour "$USD_PER_HOUR"
echo "done: results_serving/summary.md"
