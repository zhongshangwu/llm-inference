#!/usr/bin/env bash
# Summarize INFERENCE_TRACE lines from a vLLM log file or stdin.
#
# Usage:
#   grep INFERENCE_TRACE vllm.log | bash scripts/inference_trace/analyze_trace.sh
#   bash scripts/inference_trace/analyze_trace.sh vllm.log

set -euo pipefail

INPUT="${1:--}"

echo "=== INFERENCE_TRACE phase counts ==="
if [[ "$INPUT" == "-" ]]; then
  awk '/INFERENCE_TRACE/ { match($0, /phase=([^ ]+)/, a); c[a[1]]++ } END { for (p in c) print c[p], p }' | sort -rn
else
  grep INFERENCE_TRACE "$INPUT" | awk '/INFERENCE_TRACE/ { match($0, /phase=([^ ]+)/, a); c[a[1]]++ } END { for (p in c) print c[p], p }' | sort -rn
fi

echo ""
echo "=== Per-request lifecycle (schedule_req → sample → output) ==="
if [[ "$INPUT" == "-" ]]; then
  grep INFERENCE_TRACE | grep -E 'phase=(schedule_req|sample|output|tokenize|kv_alloc|kv_free)' || true
else
  grep INFERENCE_TRACE "$INPUT" | grep -E 'phase=(schedule_req|sample|output|tokenize|kv_alloc|kv_free)' || true
fi

echo ""
echo "=== Prefill vs decode steps (step_kind) ==="
if [[ "$INPUT" == "-" ]]; then
  grep INFERENCE_TRACE | grep 'phase=schedule ' | head -20 || true
else
  grep INFERENCE_TRACE "$INPUT" | grep 'phase=schedule ' | head -20 || true
fi

echo ""
echo "=== ACL graph path (Ascend only) ==="
if [[ "$INPUT" == "-" ]]; then
  grep INFERENCE_TRACE | grep 'phase=aclgraph' | head -20 || true
else
  grep INFERENCE_TRACE "$INPUT" | grep 'phase=aclgraph' | head -20 || true
fi
