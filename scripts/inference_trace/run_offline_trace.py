#!/usr/bin/env python3
"""Offline vLLM generate with INFERENCE_TRACE — edit constants below, then run::

    export VLLM_INFERENCE_TRACE=1
    export VLLM_LOGGING_LEVEL=INFO
    python scripts/inference_trace/run_offline_trace.py 2>&1 | tee /code/vllm.trace.log
    grep INFERENCE_TRACE /code/vllm.trace.log
"""

from __future__ import annotations

import os
import sys

# --- 本地部署（与 sglang-router 一致，改这里即可）---
MODEL_PATH = "/data/models/qwen3-8b"
SERVED_MODEL_NAME = "qwen3-8b"

MAX_MODEL_LEN = 16384
DTYPE = "float16"
GPU_MEMORY_UTILIZATION = 0.85
TENSOR_PARALLEL_SIZE = 1
MAX_NUM_SEQS = 8

PROMPT = "解释一下注意力机制"
MAX_TOKENS = 8
TEMPERATURE = 0.0

# trace 日志（脚本启动时写入环境变量）
ENABLE_INFERENCE_TRACE = True
ENABLE_CASE01_PROFILE = False


def main() -> int:
    if ENABLE_INFERENCE_TRACE:
        os.environ.setdefault("VLLM_INFERENCE_TRACE", "1")
        os.environ.setdefault("VLLM_LOGGING_LEVEL", "INFO")
        os.environ.setdefault("VLLM_INFERENCE_TRACE_MAX_IDS", "32")
    if ENABLE_CASE01_PROFILE:
        os.environ.setdefault("VLLM_CASE01_PROFILE", "1")

    from vllm import LLM, SamplingParams

    print(
        f"[run_offline_trace] model={MODEL_PATH!r} served={SERVED_MODEL_NAME!r} "
        f"max_tokens={MAX_TOKENS} trace={os.environ.get('VLLM_INFERENCE_TRACE', '0')}",
        file=sys.stderr,
    )

    llm = LLM(
        model=MODEL_PATH,
        max_model_len=MAX_MODEL_LEN,
        dtype=DTYPE,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        max_num_seqs=MAX_NUM_SEQS,
        trust_remote_code=True,
    )
    outputs = llm.generate(
        [PROMPT],
        SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_TOKENS),
    )

    for output in outputs:
        print(f"Prompt: {output.prompt!r}")
        print(f"Generated: {output.outputs[0].text!r}")
        print(f"Token count: {len(output.outputs[0].token_ids)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
