# 推理全链路 Debug 日志指南：从 Tokenizer 到 KV Cache

> 配合 `VLLM_INFERENCE_TRACE=1` 使用。本文把**一条请求的完整生命周期**映射到 grep 出来的每一行日志，帮助你彻底理解 prefill / decode / embedding / KV cache / ViT / Graph replay。

---

## 1. 快速启用

### 1.1 环境变量

```bash
# 主开关（教育向全链路 trace）
export VLLM_INFERENCE_TRACE=1
export VLLM_LOGGING_LEVEL=INFO

# 可选：采样（每 N 条事件打 1 条，长跑省日志）
export VLLM_INFERENCE_TRACE_EVERY=1

# 可选：限制 token id 打印长度（默认 32）
export VLLM_INFERENCE_TRACE_MAX_IDS=32

# 可选：只跟踪某个 request_id 子串
export VLLM_INFERENCE_TRACE_REQ=cmpl-

# 可选：Case01 性能向日志（scheduler batch / graph hit，与 trace 互补）
export VLLM_CASE01_PROFILE=1
```

### 1.2 抓取日志

```bash
# 改 run_offline_trace.py 顶部常量后执行
python scripts/inference_trace/run_offline_trace.py 2>&1 | tee /code/vllm.trace.log

# Transformer 底层（Q/K/V、softmax、KV cache）
python scripts/inference_trace/run_transformer_lab.py 2>&1 | tee transformer.lab.log

grep INFERENCE_TRACE /code/vllm.trace.log

# 在线服务（sglang-router + vLLM engine，与线上一致）
bash scripts/inference_trace/run_serve_trace.sh /code/vllm.log
# 发请求后: grep INFERENCE_TRACE /code/vllm.log

# 汇总各 phase 出现次数
bash scripts/inference_trace/analyze_trace.sh vllm.trace.log
```

### 1.3 日志格式

```text
INFERENCE_TRACE phase=<阶段> step=<全局序号> request_id=<可选> key=value ...
```

所有字段空格分隔、`grep` 友好。同一 engine step 内多条 `schedule_req` 表示 continuous batching 拼批。

---

## 2. 一条请求的完整生命周期（Dense 文本模型）

以 prompt `"解释一下注意力机制"`（约 8 tokens）+ `max_tokens=3` 为例：

```text
用户字符串
    │
    ▼ phase=tokenize          ← InputProcessor：chat template + tokenizer
token ids [101, 2043, ...]
    │
    ▼ phase=schedule          ← Scheduler：决定本 step 谁上车、prefill 还是 decode
    ▼ phase=schedule_req      ← 每个 request 的 num_scheduled_tokens / req_phase
    ▼ phase=kv_alloc          ← KVCacheManager：分配 block、prefix cache hit
    │
    ▼ phase=prepare_inputs    ← ModelRunner：gather input_ids、positions
    ▼ phase=attention_meta    ← block_table、slot_mapping、seq_lens
    ▼ phase=embed             ← token id → embedding（或在 model.forward 内）
    ▼ phase=forward           ← Transformer 层 + logits
    ▼ phase=sample            ← 从 logits 采样下一个 token id
    ▼ phase=detokenize        ← token id → 增量文本
    │
    ├─ decode step 2..N 重复 schedule → ... → sample → detokenize
    │
    ▼ phase=output            ← finish_reason、总输出 token 数
    ▼ phase=kv_free           ← 请求结束，释放 KV block
```

### 2.1 你应该看到的关键模式

| 阶段 | prefill 第一步 | decode 后续步 |
|---|---|---|
| `schedule` 的 `step_kind` | `prefill` 或 `mixed` | `uniform_decode` |
| `schedule_req` 的 `req_phase` | `prefill_start` | `decode` |
| `num_scheduled_tokens` | = prompt 剩余 token 数（可能 >1） | = 1 |
| `kv_alloc` 的 `num_new_tokens` | 大批量 | 1 |
| `forward` 的 `num_tokens_unpadded` | 大 | 1（× batch 中 req 数） |
| `sample` | 产出第 1 个生成 token | 每步 1 个 |

---

## 3. 各 Phase 详解（对应源码）

### 3.1 `tokenize` — Tokenizer + Chat Template

**源码**：`src/vllm/vllm/v1/engine/input_processor.py` → `process_inputs()`

**何时发生**：请求进入 engine 之前（API server 或 `LLM.generate()`）。

**关键字段**：

| 字段 | 含义 |
|---|---|
| `input_type` | `token` / `multimodal` / `embeds` |
| `prompt_len` | prompt token 数（prefill 工作量上界） |
| `prompt_token_ids` | 分词结果（截断显示） |
| `mm_features` | 多模态占位，如 `image@0:576` |
| `max_tokens` | 最多再生成多少 token |

**你要理解的事**：

- **Tokenizer** 把 UTF-8 字符串 → 整数 id 序列；chat 模型还会先套 **chat template**（在 `Renderer.render_chat()` 里，早于 `process_inputs`）。
- `prompt_len` 直接决定 **prefill 算力**：8 个 token 的 prefill 相当于一次 `[8, hidden]` 的大矩阵乘。
- 此阶段**还没有 KV cache**——cache 在 scheduler 第一次 `kv_alloc` 时才分配。

---

### 3.2 `schedule` / `schedule_req` — Continuous Batching 调度

**源码**：`src/vllm/vllm/v1/core/sched/scheduler.py` → `schedule()`

**`schedule`（batch 级）**：

| 字段 | 含义 |
|---|---|
| `step_kind` | `prefill` / `uniform_decode` / `mixed` / `empty` |
| `total_tokens` | 本 step 所有 req 的 token 总数 |
| `num_running` / `num_waiting` | 运行中 / 排队请求数 |

**`schedule_req`（request 级）**：

| 字段 | 含义 |
|---|---|
| `num_scheduled_tokens` | **本 step 为该 req 安排计算几个 token** |
| `num_computed_tokens` | 已完成 KV 的 token 数（历史长度） |
| `req_phase` | `prefill_start` / `decode` / `chunked_prefill` |
| `is_new` | 是否本 step 新加入 running batch |

**你要理解的事**：

- **Prefill**：`num_computed_tokens=0`，`num_scheduled_tokens=prompt_len`（或 chunked 的一段）。
- **Decode**：每步 `num_scheduled_tokens=1`，读全部历史 KV，只算 1 个新 token。
- **Mixed batch**：prefill 和 decode 在同一 step——这是 serving 和离线 `model.forward` 的本质区别。
- 与 `VLLM_CASE01_PROFILE` 的 `event=scheduler` 互补：Case01 偏性能归因，trace 偏 per-request 教学。

---

### 3.3 `kv_alloc` / `kv_free` — Paged KV Cache

**源码**：`src/vllm/vllm/v1/core/kv_cache_manager.py`

**`kv_alloc` 字段**：

| 字段 | 含义 |
|---|---|
| `num_new_tokens` | 本 step 要写入 KV 的 token 数 |
| `num_computed_before` | 分配前已有 KV 长度 |
| `new_block_ids` | 新分配的物理 block id（PagedAttention） |
| `prefix_cache_hit` | 是否命中 prefix caching |

**物理含义**：

```text
每个 token 在每层 attention 产生 (K, V) 向量 → 存入 block
block_size 通常 16/32 → block_id 是物理页号
slot_mapping 把 (req, position) 映射到 block 内 offset
```

- **Prefill**：一次写入 prompt 所有 token 的 KV。
- **Decode**：每步追加 1 个 token 的 KV 到已有 block 或新 block。
- **`kv_free`**：请求结束（`finish_reason`）后释放 block 回 pool。

---

### 3.4 `prepare_inputs` — 拼 Batch 输入

**源码**：

- GPU：`src/vllm/vllm/v1/worker/gpu_model_runner.py` → `_prepare_inputs()`
- Ascend：`src/vllm-ascend/vllm_ascend/worker/model_runner_v1.py` → `_prepare_inputs()`

**关键字段**：

| 字段 | 含义 |
|---|---|
| `input_ids` | 本 step 送入模型的 token id（flatten 后） |
| `positions` | 每个 token 在序列中的位置（RoPE 用） |
| `per_req_tokens` | 每个 req 贡献几个 token |
| `ascend_attn_state` | Ascend 专有：PrefillNoCache / DecodeOnly / ChunkedPrefill 等 |

**你要理解的事**：

- Continuous batching 把多个 req 的 token **拼成一条长序列** `[t0,t1,t2,...]`，用 `req_indices` 和 `cu_num_tokens` 区分边界。
- **Decode 时** `input_ids` 只有每 req 1 个 token（上一步 sample 的结果）。
- **Prefill 时** `input_ids` 是一段 prompt token。

---

### 3.5 `attention_meta` — Attention 如何读 KV

**源码**：`gpu_model_runner.py` → `_build_attention_metadata()`

**关键字段**：

| 字段 | 含义 |
|---|---|
| `block_table_head` | 每个 req 用的 KV block 列表（前 8 个） |
| `slot_mapping_head` | token → KV 物理地址 |
| `seq_lens` | 各 req 当前序列总长 |
| `max_query_len` | 本 step 最大 query 长度（prefill 大、decode 小） |

**Prefill vs Decode 在 attention 里的差异**：

| | Prefill | Decode |
|---|---|---|
| Q 长度 | prompt 段长度 | 1 |
| K/V 来源 | 本 step 刚算的 + 空 cache | 全部历史 KV cache |
| 计算特征 | 大矩阵乘，compute-bound | 小向量，memory-bound |

---

### 3.6 `embed` — Token Embedding

**源码**：`gpu_model_runner.py` → `_preprocess()`

**两种路径**：

| `path` 值 | 场景 |
|---|---|
| `token_ids_to_embedding_layer_inside_model` | 纯文本：embedding 在 `model.forward()` 内部 |
| `multimodal_embed_input_ids` | 多模态：先 ViT encode，再 scatter 到 text embedding |

**Embedding 本质**：`hidden = EmbeddingMatrix[token_id]`，形状 `[num_tokens, hidden_size]`。

---

### 3.7 `vit_encode` — 视觉编码器（多模态）

**源码**：`src/vllm/vllm/v1/worker/gpu/mm/encoder_runner.py` → `execute_mm_encoder()`

**何时出现**：`input_type=multimodal` 且 prefill 阶段。

**字段**：`modality=image`、`embed_shape=[num_patches, hidden]`。

**流程**：图像 → ViT → patch embeddings → 替换 prompt 中 `<image>` 占位 token 位置的 embedding。

---

### 3.8 `forward` — Transformer + Logits

**源码**：`execute_model()` → `_model_forward()` → `compute_logits()`

**关键字段**：

| 字段 | 含义 |
|---|---|
| `num_tokens_unpadded` / `num_tokens_padded` | 实际 token 数 vs Graph padding 后 |
| `cudagraph_mode` | FULL / NONE / ... |
| `logits_shape` | 通常 `[num_reqs, vocab_size]`（decode）或更大（prefill 末 token） |
| `ascend_attn_state` | Ascend attention 内核选择 |

**Logits**：最后一层 hidden → 线性层 → 词表大小维度的分数，供 sampling 使用。

---

### 3.9 `aclgraph` — Ascend Graph Replay（仅 vLLM-Ascend）

**源码**：`src/vllm-ascend/vllm_ascend/compilation/acl_graph.py`

| `path` | 含义 |
|---|---|
| `capture` | 首次见到该 batch shape，录制 NPU 图 |
| `replay` | 复用已录制的图，降低 host 开销 |
| `eager` | 不走红图，Python 逐算子调度 |

Decode 高并发时应大量看到 `replay` + `step_kind=uniform_decode`。

---

### 3.10 `sample` — 从 Logits 选 Token

**源码**：`sample_tokens()` → `_sample()` → `Sampler.forward()`

**字段**：`sampled_token_ids=[12345]`

**过程**：temperature / top_p / top_k 作用在 logits → 采样 1 个 id → 下一步 decode 的 `input_ids`。

---

### 3.11 `detokenize` / `output` — 回到人类可读文本

**源码**：

- `output_processor.py` → `process_outputs()`
- `detokenizer.py` → `update()`

**`detokenize`**：增量把 token id 解码成 UTF-8 片段（注意 BPE 可能一个汉字多个 token）。

**`output`**：`finish_reason=stop|length|...`，请求结束。

---

## 4. 动手实验：3 个必做 Exercise

### Exercise A：单请求 prefill → decode 分界

```bash
export VLLM_INFERENCE_TRACE=1 VLLM_LOGGING_LEVEL=INFO
# 先把 run_offline_trace.py 里 PROMPT="Hello" MAX_TOKENS=3
python scripts/inference_trace/run_offline_trace.py 2>&1 | tee /tmp/trace.log

grep 'phase=schedule ' /tmp/trace.log       # 第 1 步 step_kind=prefill
grep 'phase=schedule_req' /tmp/trace.log    # 第 1 步 req_phase=prefill_start
grep 'phase=sample' /tmp/trace.log          # 应有 3 条 decode sample
```

### Exercise B：对比 prefill 与 decode 的 token 数

```bash
grep 'phase=forward' /tmp/trace.log | grep -o 'num_tokens_unpadded=[0-9]*'
# 第 1 条应 ≈ prompt_len，后续应 = 1
```

### Exercise C：Ascend Graph replay（NPU 环境）

```bash
export VLLM_INFERENCE_TRACE=1 VLLM_CASE01_PROFILE=1
vllm serve Qwen/Qwen3-8B --max-num-seqs 8 ... 2>&1 | tee serve.log

grep 'phase=aclgraph' serve.log | awk '{print $NF}' | sort | uniq -c
# 稳定 decode 后 replay 应占多数
```

---

## 5. Phase 与源码文件速查

| phase | 主要源码文件 |
|---|---|
| `tokenize` | `vllm/v1/engine/input_processor.py` |
| `schedule` / `schedule_req` | `vllm/v1/core/sched/scheduler.py` |
| `kv_alloc` / `kv_free` | `vllm/v1/core/kv_cache_manager.py` |
| `prepare_inputs` | `gpu_model_runner.py` / `vllm_ascend/.../model_runner_v1.py` |
| `attention_meta` | `gpu_model_runner.py` → `_build_attention_metadata` |
| `ascend_attn_state` | `vllm_ascend/.../model_runner_v1.py` → `_build_attn_state` |
| `embed` | `gpu_model_runner.py` → `_preprocess` |
| `vit_encode` | `vllm/v1/worker/gpu/mm/encoder_runner.py` |
| `forward` | `execute_model` → `_model_forward` |
| `aclgraph` | `vllm_ascend/compilation/acl_graph.py` |
| `sample` | `execute_model` / `sample_tokens` |
| `detokenize` / `output` | `vllm/v1/engine/output_processor.py` |

---

## 6. 与 Case01 Profile 的关系

| 工具 | 环境变量 | 目的 |
|---|---|---|
| **INFERENCE_TRACE** | `VLLM_INFERENCE_TRACE=1` | 教学：完整请求生命周期、prefill/decode/KV/embedding |
| **CASE01_PROFILE** | `VLLM_CASE01_PROFILE=1` | 性能：scheduler batch、graph bucket、padding waste |

两者可同时开启；trace 日志量更大，建议先用单请求 offline script 学习，再用 Case01 并发压测。

---

## 7. 常见问题

**Q: 为什么看不到 `tokenize`？**  
A: 多进程模式下 InputProcessor 在 API 进程，worker 进程只有 schedule 之后。用 `LLM.generate()` 离线脚本通常能看到。

**Q: `num_tokens_padded` > `num_tokens_unpadded`？**  
A: Graph capture 需要固定 bucket size，padding 是空算力但降低 host 开销。见 `phase=aclgraph path=replay`。

**Q: 和 `VLLM_TRACE_FUNCTION=1` 区别？**  
A: `TRACE_FUNCTION` 记录每个 Python 函数调用，慢 100x+，适合 hang/crash 调试；`INFERENCE_TRACE` 只在关键节点打结构化日志，适合理解推理语义。

---

*本文对应插桩版本：vLLM 0.18.x + vLLM-Ascend 0.18.x（本仓库 `src/vllm/`、`src/vllm-ascend/`）。*
