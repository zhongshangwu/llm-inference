#!/usr/bin/env python3
"""Minimal offline inference script for studying vLLM / vLLM-Ascend trace logs.

Usage (GPU or NPU, from repo root or container)::

    export VLLM_INFERENCE_TRACE=1
    export VLLM_LOGGING_LEVEL=INFO
    # optional: also enable Case01 perf logs
    export VLLM_CASE01_PROFILE=1

    python scripts/inference_trace/run_offline_trace.py \\
        --model Qwen/Qwen3-0.6B \\
        --prompt "解释一下注意力机制" \\
        --max-tokens 8

Then grep trace lines::

    python scripts/inference_trace/run_offline_trace.py ... 2>&1 | grep INFERENCE_TRACE

Or save to file and analyze with scripts/inference_trace/analyze_trace.sh.
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run offline vLLM generate with INFERENCE_TRACE logging."
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL", "Qwen/Qwen3-0.6B"),
        help="HuggingFace model id or local path",
    )
    parser.add_argument(
        "--prompt",
        default="Hello, my name is",
        help="Single prompt string",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16,
        help="Max new tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0 = greedy)",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        default=True,
        help="Set VLLM_INFERENCE_TRACE=1 (default: on)",
    )
    parser.add_argument(
        "--no-trace",
        action="store_true",
        help="Disable VLLM_INFERENCE_TRACE",
    )
    args = parser.parse_args()

    if args.no_trace:
        os.environ.pop("VLLM_INFERENCE_TRACE", None)
    elif args.trace:
        os.environ.setdefault("VLLM_INFERENCE_TRACE", "1")
        os.environ.setdefault("VLLM_LOGGING_LEVEL", "INFO")
        os.environ.setdefault("VLLM_INFERENCE_TRACE_MAX_IDS", "32")

    from vllm import LLM, SamplingParams

    print(
        f"[run_offline_trace] model={args.model!r} max_tokens={args.max_tokens} "
        f"VLLM_INFERENCE_TRACE={os.environ.get('VLLM_INFERENCE_TRACE', '0')}",
        file=sys.stderr,
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    llm = LLM(model=args.model)
    outputs = llm.generate([args.prompt], sampling_params)

    for output in outputs:
        text = output.outputs[0].text
        print(f"Prompt: {output.prompt!r}")
        print(f"Generated: {text!r}")
        print(f"Token count: {len(output.outputs[0].token_ids)}")

    print(
        "\nTip: re-run and pipe stderr through "
        "'grep INFERENCE_TRACE' to see the full request lifecycle.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
