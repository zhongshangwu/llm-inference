# Transformer 底层教学实验指南

> 脚本：`scripts/inference_trace/run_transformer_lab.py`  
> 与 `run_offline_trace.py` + `INFERENCE_TRACE` 组成**上下两层**学习体系。

| 层级 | 工具 | 回答的问题 |
|---|---|---|
| **框架层** | `INFERENCE_TRACE` / vLLM | 请求怎么调度、KV block 怎么分、graph 怎么 replay |
| **模型层** | `run_transformer_lab.py` | Q/K/V 是什么 shape、softmax 怎么算、prefill 和 decode 数学上差在哪 |

---

## 1. 运行

```bash
python scripts/inference_trace/run_transformer_lab.py 2>&1 | tee scripts/inference_trace/transformer.lab.log
```

**对照阅读（推荐）**：[`scripts/inference_trace/transformer.lab.annotated.md`](../scripts/inference_trace/transformer.lab.annotated.md) — 基于你的实测 log 逐段讲解，含 Tokenizer / GQA / QKV / softmax / decode 延伸专题与自测题。

改脚本顶部常量：

```python
MODEL_PATH = "/data/models/qwen3-8b"
PROMPT = "解释一下注意力机制"
NUM_DECODE_STEPS = 3
DETAIL_LAYER_INDICES = (0, -1)  # 第 0 层和最后一层展开
```

依赖：`transformers`、`torch`（容器里通常已有）；自动选择 NPU / CUDA / CPU。

---

## 2. 输出结构（6 个 Section）

### Section 0 — 环境

设备与 dtype。NPU 上用 `float16`；CPU 会自动升到 `float32`。

### Section 1 — Tokenizer

```text
prompt_len = 8
input_ids = [151644, 872, ...]
[0] id=151644  '<|im_start|>'
...
```

**要理解**：

- Chat 模型先套 **chat template** 再 tokenize，不是裸字符串直接切。
- `prompt_len` = prefill 要处理的 token 数 ≈ 第一次大矩阵乘的规模。

### Section 2 — 模型配置

Qwen3-8B 典型值（以你本地 `config.json` 为准）：

| 字段 | 典型值 | 含义 |
|---|---|---|
| `num_hidden_layers` | 36 | Transformer 层数 |
| `hidden_size` | 4096 | 每个 token 的向量维度 |
| `num_attention_heads` | 32 | Q 的头数 |
| `num_key_value_heads` | 8 | K/V 头数（GQA） |
| `head_dim` | 128 | 4096/32 |

### Section 3 — Embedding

```text
embed_weight: shape=(152064, 4096)   # vocab × hidden
inputs_embeds: shape=(1, 8, 4096)    # batch × seq × hidden
```

**公式**：`inputs_embeds[i] = embed_weight[input_ids[i]]`

这就是「token id → 向量」；多模态时图像 patch 会**替换**某些位置的 embedding（ViT 输出）。

### Section 4 — Prefill

#### 4.1 整体 forward

```text
logits: shape=(1, 8, 152064)   # 每个位置对词表的打分
past_key_values: 36 层
layer0 K: shape=(1, 8, 8, 128)  # [batch, kv_heads, seq, head_dim]
```

**要理解**：

- **Prefill** = 8 个 token 同时过 36 层 Transformer。
- 每层 attention 产出 K、V，**按时间维堆叠**进 `past_key_values`。
- 采样第一个新 token 用 `logits[0, -1, :]`（最后一个 prompt 位置）。

#### 4.2 单层显式 Attention（Layer 0 展开）

```text
hidden_in:  (1, 8, 4096)
Q:          (1, 32, 8, 128)    # 32 个 head，8 个 query 位置
K:          (1, 32, 8, 128)    # GQA 时内部 8 kv_heads broadcast 到 32
V:          (1, 32, 8, 128)
scores:     (1, 32, 8, 8)      # Q_len × KV_len
attn_weights: softmax(scores)
attn_out:   (1, 8, 4096)
```

**公式（单 head）**：

```text
scores[t, s] = dot(Q[t], K[s]) / sqrt(head_dim)
weights = softmax(scores, dim=-1)   # 对 key 维度
output[t] = sum_s weights[t,s] * V[s]
```

**Causal mask**：prefill 时 `scores` 上三角为 `-inf`，token `t` 只能看 `≤ t` 的 key。

脚本会打印 Head-0 的权重矩阵（prompt 较短时），你会看到**下三角有值、上三角为 0**。

#### 4.3 一层里还有什么（脚本未逐步打印，但你要知道）

每层在 attention 之后还有：

```text
residual → RMSNorm → MLP (gate/up/down) → residual
```

Attention 只占一层算力的一部分；MLP 是另一个大矩阵乘。

### Section 5 — Decode

每步：

```text
input_ids: (1, 1)           # 只有新生成的 1 个 token
cache_len: 8 → 9 → 10 ...   # 历史 K/V 长度
Q: (1, 32, 1, 128)          # 只有 1 个 query
K: (1, 32, 9, 128)          # 历史 8 + 新 1
scores: (1, 32, 1, 9)       # 1 行 × 9 列
```

**Prefill vs Decode 核心差异**：

| | Prefill | Decode |
|---|---|---|
| Q 长度 | prompt_len（大） | 1 |
| K/V 长度 | 与 Q 相同（同时算） | 历史 cache + 1 |
| 主要瓶颈 | 算力（大矩阵） | 读 KV（memory-bound） |
| KV cache | 新建 | 只 append 新 K/V |

Decode 时 softmax 只有 **1 行**，对全部历史 key 做加权——这就是「生成每个字都要看一遍之前所有字」的数学形式。

### Section 6 — 与 vLLM 对照

见脚本末尾对照表。重点：

- vLLM 的 `block_table` / `slot_mapping` = 把逻辑 KV 存到物理 block（PagedAttention）。
- `phase=kv_alloc` 的 `new_block_ids` = 逻辑 cache 在扩容时要新申请的页。

---

## 3. 推荐学习顺序

```text
Day 1  run_transformer_lab.py     # 搞懂 Q/K/V、prefill/decode
Day 2  run_offline_trace.py       # 看 vLLM 怎么调度同一件事
Day 3  对照本文 Section 6        # 把两层概念叠在一起
Day 4  改 NUM_DECODE_STEPS、换 PROMPT 复跑
```

---

## 4. 常见问题

**Q: 和 FlashAttention / Ascend 融合算子关系？**  
数学完全相同；生产内核把 QK^T、softmax、乘 V 融合成一个算子，不物化完整 scores 矩阵。教学脚本**故意**物化 scores 让你看见 softmax。

**Q: 为什么手算 attention 和 model.forward 结果可能略有数值差？**  
手算走教学路径；真实 forward 可能有融合精度、不同 kernel 顺序。shape 和 mask 逻辑一致即可。

**Q: prompt 太长看不到 softmax 矩阵？**  
调大 `MAX_SEQ_FOR_SOFTMAX_PRINT`，或换短 prompt。

**Q: 想看更多层？**  
`DETAIL_LAYER_INDICES = (0, 1, 17, -1)`。

---

## 5. 与主干文章的关系

- 框架调度 / KV block / Graph：[`deep_dive_inference_frameworks_mindie_vllm_ascend.md`](deep_dive_inference_frameworks_mindie_vllm_ascend.md) Part II  
- vLLM trace 读法：[`inference_trace_guide.md`](inference_trace_guide.md)  
- 本指南：Part II 的**数学底座**
