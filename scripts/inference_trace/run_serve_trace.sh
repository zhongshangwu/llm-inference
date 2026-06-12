#!/usr/bin/env bash
# Start local Qwen3-8B via sglang-router (vLLM engine) with INFERENCE_TRACE enabled.
#
# Matches production deployment:
#   model=/data/models/qwen3-8b  served-model-name=qwen3-8b  port=8080
#
# Usage:
#   bash scripts/inference_trace/run_serve_trace.sh
#   bash scripts/inference_trace/run_serve_trace.sh /code/vllm.log   # custom log path
#
# Then send a request and grep trace:
#   curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
#     -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"Hello"}],"max_tokens":8}'
#   grep INFERENCE_TRACE /code/vllm.log

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/data/models/qwen3-8b}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-8b}"
PORT="${PORT:-8080}"
LOG_FILE="${1:-/code/vllm.log}"

export VLLM_INFERENCE_TRACE="${VLLM_INFERENCE_TRACE:-1}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
export VLLM_INFERENCE_TRACE_MAX_IDS="${VLLM_INFERENCE_TRACE_MAX_IDS:-32}"

# Optional: scheduler / graph perf logs (Case01)
# export VLLM_CASE01_PROFILE=1

echo "[run_serve_trace] model=${MODEL_PATH} served=${SERVED_MODEL_NAME} port=${PORT}"
echo "[run_serve_trace] log -> ${LOG_FILE}"
echo "[run_serve_trace] VLLM_INFERENCE_TRACE=${VLLM_INFERENCE_TRACE}"

exec sglang-router \
  --model "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --port "${PORT}" \
  --replicas 1 \
  --engine vllm \
  --engine-args "\
    --max-model-len 16384 \
    --dtype float16 \
    --gpu-memory-utilization 0.85 \
    --tensor-parallel-size 1 \
    --max-num-seqs 8 \
    --enable-auto-tool-choice \
    --tool-call-parser=hermes \
  " \
  2>&1 | tee "${LOG_FILE}"
