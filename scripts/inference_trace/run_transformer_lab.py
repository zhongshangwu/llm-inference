#!/usr/bin/env python3
# ruff: noqa: T201
"""Transformer 底层教学实验：Tokenizer → Embedding → Q/K/V → Softmax → KV Cache → Decode.

与 run_offline_trace.py（vLLM serving 层）互补。本脚本用 HuggingFace Transformers eager 前向，
逐步打印 tensor shape 和 Attention 数学，帮助理解 prefill / decode 在模型内部的差异。

运行::

    python scripts/inference_trace/run_transformer_lab.py 2>&1 | tee transformer.lab.log

读法见 docs/transformer_lab_guide.md
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

# --- 与线上一致 ---
MODEL_PATH = "/data/models/qwen3-8b"
PROMPT = "解释一下注意力机制"

NUM_DECODE_STEPS = 3
DETAIL_LAYER_INDICES = (0, -1)  # 展开 Q/K/V/softmax；-1 = 最后一层
MAX_SEQ_FOR_SOFTMAX_PRINT = 12
PRINT_ALL_LAYER_SUMMARY = True
DTYPE = "float16"
DEVICE = "auto"


def banner(title: str) -> None:
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def subsection(title: str) -> None:
    print(f"\n--- {title} ---")


def shape_str(t: torch.Tensor | None) -> str:
    if t is None:
        return "None"
    return f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device}"


def teach(msg: str) -> None:
    print(f"  [讲解] {msg}")


def log_kv(key: str, value: Any) -> None:
    print(f"  {key}: {value}")


def resolve_device() -> torch.device:
    if DEVICE != "auto":
        return torch.device(DEVICE)
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_npu  # type: ignore[import-not-found]

        if torch_npu.npu.is_available():
            return torch.device("npu")
    except ImportError:
        pass
    return torch.device("cpu")


def resolve_dtype(device: torch.device) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dt = mapping[DTYPE]
    if device.type == "cpu" and dt in (torch.float16, torch.bfloat16):
        teach("CPU 上 float16/bfloat16 较慢，自动改用 float32")
        return torch.float32
    return dt


def apply_rope(q, k, cos, sin):
    try:
        from transformers.models.qwen3.modeling_qwen3 import (  # type: ignore
            apply_rotary_pos_emb,
        )
    except ImportError:
        from transformers.models.qwen2.modeling_qwen2 import (  # type: ignore
            apply_rotary_pos_emb,
        )
    return apply_rotary_pos_emb(q, k, cos, sin)


@dataclass
class AttentionTrace:
    layer_idx: int
    phase: str
    hidden_in: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    attn_scores: torch.Tensor | None = None
    attn_weights: torch.Tensor | None = None
    attn_out: torch.Tensor | None = None


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA：将 kv_heads broadcast 到 num_attention_heads（与 Qwen3 官方一致）。"""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, dim)


def _attn_dims(attn_module: torch.nn.Module) -> tuple[int, int, int]:
    """Qwen3Attention 用 config 存头数，无 num_heads 属性。"""
    cfg = attn_module.config
    num_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = attn_module.head_dim
    return num_heads, num_kv_heads, head_dim


def compute_position_embeddings(
    model, hidden_states: torch.Tensor, position_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE cos/sin 在 Qwen3Model.rotary_emb 上算，再传入各层 attention。"""
    with torch.inference_mode():
        return model.model.rotary_emb(hidden_states, position_ids)


def trace_attention_layer(
    attn_module: torch.nn.Module,
    hidden_states: torch.Tensor,
    layer_idx: int,
    phase: str,
    past_key_value: tuple[torch.Tensor, torch.Tensor] | None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    print_softmax: bool,
) -> AttentionTrace:
    # hook 捕获的 tensor 在 inference_mode 下创建；手算 attention 须在同一模式内执行
    with torch.inference_mode():
        hidden_states = hidden_states.detach().clone()
        num_heads, num_kv_heads, head_dim = _attn_dims(attn_module)
        bsz, q_len, _ = hidden_states.shape
        q_shape = (bsz, q_len, num_heads, head_dim)
        kv_shape = (bsz, q_len, num_kv_heads, head_dim)

        # 与 modeling_qwen3.Qwen3Attention.forward 相同顺序
        query_states = attn_module.q_norm(
            attn_module.q_proj(hidden_states).view(q_shape)
        ).transpose(1, 2)
        key_states = attn_module.k_norm(
            attn_module.k_proj(hidden_states).view(kv_shape)
        ).transpose(1, 2)
        value_states = attn_module.v_proj(hidden_states).view(kv_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rope(query_states, key_states, cos, sin)

        if past_key_value is not None:
            past_k, past_v = past_key_value
            key_states = torch.cat([past_k, key_states], dim=2)
            value_states = torch.cat([past_v, value_states], dim=2)

        n_rep = getattr(attn_module, "num_key_value_groups", num_heads // num_kv_heads)
        k_broad = repeat_kv(key_states, n_rep)
        v_broad = repeat_kv(value_states, n_rep)

        scaling = getattr(attn_module, "scaling", 1.0 / math.sqrt(head_dim))
        scores = torch.matmul(query_states, k_broad.transpose(2, 3)) * scaling

        kv_len = k_broad.shape[2]
        if q_len == kv_len and q_len > 1:
            mask = torch.triu(
                torch.full((q_len, kv_len), float("-inf"), device=scores.device),
                diagonal=1,
            )
            scores = scores + mask.view(1, 1, q_len, kv_len)

        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )
        attn_out = torch.matmul(attn_weights, v_broad)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        attn_out = attn_module.o_proj(attn_out)

        trace = AttentionTrace(
            layer_idx=layer_idx,
            phase=phase,
            hidden_in=hidden_states,
            q=query_states,
            k=k_broad,
            v=v_broad,
            attn_scores=scores,
            attn_weights=attn_weights,
            attn_out=attn_out,
        )
    _print_attention_trace(trace, print_softmax=print_softmax)
    return trace


def _print_attention_trace(trace: AttentionTrace, *, print_softmax: bool) -> None:
    subsection(f"Layer {trace.layer_idx} | {trace.phase}")
    log_kv("hidden_in", shape_str(trace.hidden_in))
    teach("线性投影：hidden → Q, K, V")
    log_kv("Q", shape_str(trace.q))
    log_kv("K (含历史 cache)", shape_str(trace.k))
    log_kv("V", shape_str(trace.v))
    teach(
        "scores = Q @ K^T / sqrt(head_dim)；"
        f"当前 scores {shape_str(trace.attn_scores)}"
    )
    log_kv("attn_weights (softmax 后)", shape_str(trace.attn_weights))
    log_kv("attn_out", shape_str(trace.attn_out))

    if print_softmax and trace.attn_weights is not None:
        w = trace.attn_weights[0, 0].float().cpu()
        q_len, kv_len = w.shape
        teach(f"Head-0 权重矩阵 ({q_len}×{kv_len})，行=query 位，列=key 位：")
        for i in range(min(q_len, 8)):
            row = " ".join(f"{x:.3f}" for x in w[i].tolist())
            print(f"    q[{i}]: {row}")
        if q_len > 8:
            print("    ...")
        if trace.phase.startswith("prefill"):
            teach("prefill：上三角为 0（causal mask），每个 token 只能看自己和之前的 token。")
        else:
            teach("decode：Q 只有 1 行，权重覆盖全部历史 K（长度=已生成 token 数）。")


def capture_layer_inputs(model, input_ids, past_key_values=None, position_ids=None):
    """单次 forward，捕获各层 input_layernorm 输出（即进入 self_attn 的 hidden）。"""
    layers = model.model.layers
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(idx: int):
        def hook(_m, _inp, out):
            # out = RMSNorm(hidden)，与 self_attn 实际输入一致
            captured[idx] = out.detach()

        return hook

    detail = {i if i >= 0 else len(layers) + i for i in DETAIL_LAYER_INDICES}
    for idx in detail:
        # 新版 Transformers 的 self_attn.forward 可能全是 kwargs，inp 为空；
        # 改 hook input_layernorm 的输出更稳。
        handles.append(layers[idx].input_layernorm.register_forward_hook(make_hook(idx)))

    with torch.inference_mode():
        model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            position_ids=position_ids,
            use_cache=False,
        )
    for h in handles:
        h.remove()

    missing = detail - captured.keys()
    if missing:
        raise RuntimeError(
            f"未能捕获 layer hidden states: {sorted(missing)}；"
            "请检查 DETAIL_LAYER_INDICES 或 Transformers 版本。"
        )
    return captured


def main() -> int:
    device = resolve_device()
    dtype = resolve_dtype(device)

    banner("0. 环境")
    log_kv("MODEL_PATH", MODEL_PATH)
    log_kv("device", device)
    log_kv("dtype", dtype)
    teach("Eager Transformers 前向，看清 tensor 形状与 Attention 数学（非 vLLM 吞吐测试）。")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    banner("1. Tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": PROMPT}]
        input_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
        teach("chat_template 把多轮对话格式化成模型输入 token 序列。")
    else:
        input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids

    input_ids = input_ids.to(device)
    prompt_len = input_ids.shape[1]
    tokens = input_ids[0].tolist()
    log_kv("prompt", repr(PROMPT))
    log_kv("prompt_len", prompt_len)
    log_kv("input_ids", tokens)
    for i, tid in enumerate(tokens):
        print(f"    [{i}] id={tid:6d}  {tokenizer.decode([tid])!r}")
    teach("Tokenizer 把 UTF-8 文本切成 subword token；prefill 计算量 ∝ prompt_len。")

    banner("2. 模型配置")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, trust_remote_code=True, torch_dtype=dtype
    ).to(device)
    model.eval()
    cfg = model.config
    num_layers = cfg.num_hidden_layers
    hidden_size = cfg.hidden_size
    num_heads = cfg.num_attention_heads
    num_kv_heads = getattr(cfg, "num_key_value_heads", num_heads)
    head_dim = getattr(cfg, "head_dim", hidden_size // num_heads)

    log_kv("num_hidden_layers", num_layers)
    log_kv("hidden_size", hidden_size)
    log_kv("num_attention_heads (Q)", num_heads)
    log_kv("num_key_value_heads (K/V)", num_kv_heads)
    log_kv("head_dim", head_dim)
    log_kv("vocab_size", cfg.vocab_size)
    teach("GQA：K/V 头数 ≤ Q 头数，KV cache 按 kv_heads 存，计算时 broadcast 到全部 Q heads。")

    banner("3. Embedding 查表")
    embed = model.get_input_embeddings()
    with torch.inference_mode():
        inputs_embeds = embed(input_ids)
    log_kv("embed_weight", shape_str(embed.weight))
    log_kv("inputs_embeds", shape_str(inputs_embeds))
    teach(f"每个 token id 查一行 [{hidden_size}] 向量 → 得到 [{prompt_len}, {hidden_size}]。")

    banner("4. Prefill（整段 prompt 一次 forward）")
    teach("一次送入全部 prompt token；每层算出 K/V 并写入 past_key_values。")
    with torch.inference_mode():
        prefill = model(input_ids=input_ids, use_cache=True, return_dict=True)

    logits = prefill.logits
    past_kv = prefill.past_key_values
    log_kv("logits", shape_str(logits))
    teach("logits[b,t,v]：位置 t 上对词表每个字的打分；采样一般用 logits[:,-1,:]。")

    next_id = int(logits[0, -1].argmax().item())
    log_kv("last position argmax", f"{next_id} {tokenizer.decode([next_id])!r}")

    k0, v0 = past_kv[0]
    log_kv("past_key_values 层数", len(past_kv))
    log_kv("layer0 K", shape_str(k0))
    log_kv("layer0 V", shape_str(v0))
    teach(f"KV cache 每层: [batch, kv_heads, seq_len, head_dim]，prefill 后 seq_len={k0.shape[2]}。")

    if PRINT_ALL_LAYER_SUMMARY:
        subsection("各层 KV cache（prefill 后）")
        for i, (pk, pv) in enumerate(past_kv):
            print(f"  layer{i:2d}: K{tuple(pk.shape)}  V{tuple(pv.shape)}")

    position_ids = torch.arange(prompt_len, device=device).unsqueeze(0)
    captured = capture_layer_inputs(model, input_ids, position_ids=position_ids)
    detail = {i if i >= 0 else num_layers + i for i in DETAIL_LAYER_INDICES}
    pos_emb = compute_position_embeddings(
        model, captured[min(detail)], position_ids
    )
    for idx in sorted(detail):
        trace_attention_layer(
            model.model.layers[idx].self_attn,
            captured[idx],
            idx,
            "prefill",
            past_key_value=None,
            position_embeddings=pos_emb,
            print_softmax=prompt_len <= MAX_SEQ_FOR_SOFTMAX_PRINT,
        )

    banner(f"5. Decode（每步 1 token，共 {NUM_DECODE_STEPS} 步）")
    teach("每步 input_ids=[1,1]，Q 长度=1；K/V 从 cache 读全部历史再 append 新 K/V。")

    past = past_kv
    next_token = next_id

    for step in range(NUM_DECODE_STEPS):
        subsection(f"Decode step {step + 1}")
        cache_len = past[0][0].shape[2]
        new_ids = torch.tensor([[next_token]], device=device)
        pos = torch.tensor([[cache_len]], device=device)
        log_kv("input token", f"id={next_token} {tokenizer.decode([next_token])!r}")
        log_kv("position_id", int(pos.item()))
        log_kv("cache_len before forward", cache_len)

        # 教学：layer0 手算 attention（past = 本步 forward 之前的 cache）
        cap = capture_layer_inputs(model, new_ids, past_key_values=past, position_ids=pos)
        if 0 in cap:
            pos_emb_dec = compute_position_embeddings(model, cap[0], pos)
            trace_attention_layer(
                model.model.layers[0].self_attn,
                cap[0],
                0,
                f"decode_step_{step + 1}",
                past_key_value=past[0],
                position_embeddings=pos_emb_dec,
                print_softmax=True,
            )

        with torch.inference_mode():
            dec = model(
                input_ids=new_ids,
                past_key_values=past,
                position_ids=pos,
                use_cache=True,
                return_dict=True,
            )
        past = dec.past_key_values
        next_token = int(dec.logits[0, -1].argmax().item())
        log_kv("layer0 K after forward", shape_str(past[0][0]))
        teach(f"cache seq_len 增至 {past[0][0].shape[2]}；下一步继续 append。")

    banner("6. 与 vLLM INFERENCE_TRACE 对照")
    print("""
  本脚本 (Transformers)          vLLM trace
  ---------------------          ----------
  Tokenizer / input_ids      →   phase=tokenize
  embed_tokens               →   phase=embed
  prefill forward            →   schedule(prefill) + forward
  past_key_values            →   kv_alloc (分页 block 存储)
  decode 单 token            →   schedule(decode) + forward
  argmax                     →   phase=sample
  decode token piece         →   phase=detokenize

  数学相同；vLLM 额外做 continuous batching、paged KV、ACL graph。
  建议：先本脚本 → 再 run_offline_trace.py。
""")

    teach("实验结束。可改 PROMPT / NUM_DECODE_STEPS / DETAIL_LAYER_INDICES 继续。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
