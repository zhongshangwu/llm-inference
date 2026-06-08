下面给你一份可以直接交给 **AI coding 工具 / repo agent / Cursor / Claude Code / Codex 类工具**使用的“写作指导文档”。目标不是让它写一个泛泛的大纲，而是强制它**基于源码证据**，写出一篇对标 Google / Meta / NVIDIA / Anthropic 工程博客级别的深度技术文章。

你可以把下面整段保存成：

```text
docs/ai_writer_instructions.md
```

然后让 AI coding 工具读取它，并在仓库根目录执行。

---

# AI Coding 工具写作指导文档：基于 mindie-llm / vLLM / vLLM-Ascend 源码撰写大模型推理框架深度技术文章

## 0. 你的任务

你是一个**高级推理系统工程师 + 技术写作者**。

你需要基于当前代码仓库中的源码、配置、脚本、日志、profile 数据和文档，撰写一篇完整的深度技术文章，主题为：

> **大模型推理框架原理深度解析：从 MindIE、vLLM 到 vLLM-Ascend**

文章需要解释这些推理框架：

- `mindie-llm`
- `vllm`
- `vllm-ascend`
- ATB / atb-models
- CANN / ACL / Runtime
- Ascend NPU profiling
- scheduler / batching / KV cache / graph replay / decode execution

**重要要求：**

你不能只写大纲。  
你不能写泛泛而谈的介绍。  
你必须基于源码逐层分析，引用具体文件、类、函数、配置、调用链、日志字段和 profile 证据。  
每个重要结论都要有“源码证据”或“实验/profile 证据”。

最终输出一篇完整 Markdown 文章，建议文件名：

```text
docs/deep_dive_inference_frameworks_mindie_vllm_ascend.md
```

---

# 1. 写作目标

这篇文章的目标读者是：

- 大模型推理引擎工程师；
- NPU / GPU 性能工程师；
- vLLM / MindIE / CANN / ATB 使用者；
- 负责线上推理服务性能优化的工程团队；
- 想理解 Ascend 上 LLM serving 架构的技术读者。

文章必须回答以下问题：

## 1.1 系统架构问题

1. MindIE 是什么？
2. vLLM 是什么？
3. vLLM-Ascend 是什么？
4. ATB / atb-models 是什么？
5. CANN / ACL / Runtime 在推理链路中处于什么位置？
6. 这些组件如何串起来完成一次 LLM 请求？

## 1.2 请求生命周期问题

一次请求从 HTTP / API 进入，到生成 token 返回，中间经历：

1. 请求接入；
2. tokenizer；
3. scheduler；
4. prefill；
5. decode；
6. KV cache 分配；
7. batch 合并；
8. model runner；
9. graph / eager / replay；
10. sampling；
11. stream output；
12. request finish。

要求基于源码画出并解释完整链路。

## 1.3 调度与 batch 问题

必须解释：

1. vLLM scheduler 如何选择请求？
2. `max-num-seqs` 影响什么？
3. `max-num-batched-tokens` 影响什么？
4. prefill 和 decode 的 batch 逻辑有何区别？
5. continuous batching 是如何实现的？
6. 为什么 decode batch 对 throughput 影响巨大？
7. MindIE 是否有类似调度机制？源码或配置中在哪里体现？

## 1.4 KV Cache 问题

必须解释：

1. KV cache 为什么是 LLM serving 的核心资源？
2. vLLM 的 block manager / paged attention 思路；
3. Ascend vLLM 中 KV cache 如何适配 NPU；
4. MindIE / ATB 中 KV cache 可能如何组织；
5. KV cache 对 max concurrency、HBM、decode TPS 的影响；
6. 如何从源码或配置看 KV cache block size、num blocks、cache dtype 等。

## 1.5 Graph / Cudagraph / ACLGraph 问题

必须解释：

1. vLLM 的 cudagraph 在 Ascend 上对应什么？
2. `FULL_DECODE_ONLY` 是什么？
3. `PIECEWISE` 与 `FULL` 有何区别？
4. `cudagraph_capture_sizes` / graph bucket 是什么？
5. capture / replay 的源码路径在哪里？
6. 为什么 graph replay 可以降低 Host overhead？
7. 为什么 graph 后 stream 数可能减少？
8. 为什么 `NOTIFY_WAIT` / `EVENT_WAIT` 可能更明显？
9. Graph 模式下 Task Wait 为什么容易被误读？

## 1.6 NPU Profile 问题

必须解释：

1. msprof 能采什么？
2. application-level profile 和 sys-devices profile 的区别；
3. `AI Core Busy` 如何理解；
4. `HBM Read/Write` 如何理解；
5. `Task Duration` 与 `Task Wait` 的区别；
6. `Computing / Communication / Free` 如何读；
7. `EventSynchronize` / `StreamSynchronize` / `ModelExecute` / `LaunchKernelV2` 意味着什么；
8. 为什么 MindIE daemon 不容易被 `msprof --application` 采到；
9. 如果只能采 `msprof --sys-devices`，结论边界是什么。

## 1.7 性能 Case 问题

必须结合已有 Case01 数据解释：

1. 为什么 `113621 → 121746` 开启 `FULL_DECODE_ONLY` 后 TPS 提升？
2. 为什么这个提升不是 batch 变大导致的？
3. 如何从 CASE01_PROFILE 日志和 msprof 数据闭合原因？
4. 为什么 `121746 → 141724` 在 C=8 下仍有额外收益？
5. 为什么该收益目前只能解释到“replay 更密 + 单次 replay 略快”，还不能完全归因？
6. 文章如何严谨表达“现象已证实，根因未闭合”？

---

# 2. 强制写作原则

## 2.1 不能只写结论，必须写证据链

每一个重要结论必须使用以下格式之一：

```markdown
**结论**：xxx

**源码证据**：
- `path/to/file.py::ClassName.method_name`
- 关键逻辑：xxx

**运行时证据**：
- 日志字段：xxx
- profile 指标：xxx

**解释**：
xxx
```

或者：

```markdown
从源码看，`xxx` 在 `path/to/file.py` 中完成。关键流程是：

1. xxx
2. xxx
3. xxx

这对应 profile 中的：
- xxx
- xxx
```

## 2.2 不能用模糊词替代源码分析

禁止泛泛写：

```text
vLLM 会进行调度
MindIE 使用高性能后端
Graph 可以减少开销
KV cache 很重要
```

必须写成：

```text
vLLM 的调度入口位于 xxx，核心类是 xxx，调度结果包含 xxx 字段。
这些字段随后传递给 xxx，最终影响 xxx。
```

## 2.3 所有不确定内容必须标注不确定性

如果源码中无法确认，必须写：

```markdown
目前从公开源码/当前仓库中无法确认 xxx。
根据配置/日志/依赖关系，推测 xxx。
该推测需要通过 xxx 进一步验证。
```

特别是 MindIE / ATB 内部机制，不能臆造。

## 2.4 不得虚构源码路径

你必须先搜索仓库，确认文件存在，再引用。  
不能编造：

```text
mindie/scheduler.py
```

除非仓库中真实存在。

## 2.5 文章必须有足够深度

最终文章不少于：

```text
20,000 中文字
```

如果单次输出受限，可以分多篇：

```text
Part 1: 架构与请求生命周期
Part 2: Scheduler / KV Cache / Graph
Part 3: Ascend Profile 与 Case01 性能分析
```

但每一部分都必须是完整正文，而不是大纲。

---

# 3. 仓库扫描要求

开始写作前，必须先完成源码索引。

## 3.1 扫描仓库结构

执行或等价完成：

```bash
find . -maxdepth 3 -type d | sort
```

整理出：

```markdown
## 仓库结构索引

- `mindie-llm/`: xxx
- `vllm/`: xxx
- `vllm-ascend/`: xxx
- `docs/`: xxx
- `experiments/`: xxx
- `05_cases/`: xxx
```

如果目录名不同，以实际仓库为准。

## 3.2 搜索关键类和函数

必须搜索以下关键词，并记录真实路径。

### vLLM 调度相关

```bash
grep -Rni "class Scheduler" .
grep -Rni "def schedule" .
grep -Rni "num_scheduled_reqs" .
grep -Rni "max_num_seqs" .
grep -Rni "max_num_batched_tokens" .
grep -Rni "SchedulerOutput" .
```

### KV cache 相关

```bash
grep -Rni "KVCache" .
grep -Rni "BlockManager" .
grep -Rni "block_size" .
grep -Rni "kv_cache" .
grep -Rni "PagedAttention" .
```

### Graph / cudagraph / ACLGraph 相关

```bash
grep -Rni "cudagraph" .
grep -Rni "FULL_DECODE_ONLY" .
grep -Rni "PIECEWISE" .
grep -Rni "ACLGraph" .
grep -Rni "capture" .
grep -Rni "replay" .
grep -Rni "cudagraph_capture_sizes" .
```

### vLLM-Ascend 相关

```bash
grep -Rni "NPUModelRunner" .
grep -Rni "torch_npu" .
grep -Rni "ascend" .
grep -Rni "acl" .
grep -Rni "graph" .
```

### MindIE / ATB 相关

```bash
grep -Rni "MindIE" .
grep -Rni "mindie" .
grep -Rni "ATB" .
grep -Rni "atb" .
grep -Rni "atb-models" .
grep -Rni "KV" .
grep -Rni "batch" .
grep -Rni "scheduler" .
grep -Rni "profile" .
```

### Profile 相关

```bash
grep -Rni "CASE01_PROFILE" .
grep -Rni "msprof" .
grep -Rni "AI_CORE" .
grep -Rni "Task Wait" .
grep -Rni "ModelExecute" .
grep -Rni "StreamSynchronize" .
grep -Rni "EventSynchronize" .
```

---

# 4. 必须产出源码索引表

在正式文章之前，先生成一个内部索引文件：

```text
docs/source_index_for_article.md
```

内容格式如下：

```markdown
# Source Index for Inference Framework Article

## Scheduler

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| vLLM scheduler | `xxx` | `Scheduler.schedule` | xxx |
| scheduler output | `xxx` | `SchedulerOutput` | xxx |

## KV Cache

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|

## Graph

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|

## Ascend Backend

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|

## MindIE / ATB

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|

## Profiling / Case01

| 主题 | 文件 | 类/函数/数据 | 说明 |
|---|---|---|---|
```

**只有完成这个索引，才能开始写最终文章。**

---

# 5. 文章最终结构

最终文章建议结构如下。

---

# 标题

```markdown
# 大模型推理框架原理深度解析：从 MindIE、vLLM 到 vLLM-Ascend
```

副标题：

```markdown
> 基于源码、运行时日志与 Ascend msprof 的 LLM Serving 技术深潜
```

---

# 0. 摘要

摘要必须包含：

1. 本文分析对象；
2. 为什么推理框架性能复杂；
3. MindIE、vLLM、vLLM-Ascend、ATB、CANN 的关系；
4. 本文如何基于源码和 profile 分析；
5. Case01 的关键发现。

摘要不能超过 1000 字，但要具体。

---

# 1. 为什么 LLM Serving 不只是 `model.forward`

必须讲清楚：

```text
离线推理 model.forward
```

和

```text
在线 serving decode loop
```

的区别。

必须包含：

- prefill 和 decode 的不同；
- 每 token 调度；
- continuous batching；
- KV cache；
- sampling；
- request lifecycle；
- Host overhead；
- NPU/GPU 利用率；
- batch 与 latency tradeoff。

推荐图：

```text
Request Queue
   ↓
Scheduler
   ↓
Prefill / Decode Batch
   ↓
Model Executor
   ↓
KV Cache
   ↓
Sampling
   ↓
Response Stream
```

---

# 2. Ascend LLM 推理软件栈全景

必须解释：

```text
MindIE / vLLM / vLLM-Ascend / ATB / atb-models / CANN / ACL / Runtime / NPU
```

推荐图：

```text
OpenAI API / HTTP
        ↓
Serving Engine
        ↓
Scheduler / KV Cache / Sampling
        ↓
Model Runner / Model Executor
        ↓
Graph / Attention / MLP / Custom Ops
        ↓
CANN ACL / Runtime
        ↓
Ascend Stream / AI Core / HBM
```

必须分两条栈：

## 2.1 vLLM-Ascend 栈

```text
vLLM
  → vLLM-Ascend
  → torch-npu / CANN
  → Ascend NPU
```

## 2.2 MindIE 栈

```text
MindIE Service
  → atb-models
  → ATB
  → CANN / ACL
  → Ascend NPU
```

必须说明：

- MindIE 是 serving/engine；
- ATB 是 Transformer 加速库；
- atb-models 是模型适配层；
- CANN 是底层计算栈；
- ACL 是应用接口；
- Runtime 负责 stream/task/event/kernel。

---

# 3. 一次请求的完整生命周期

必须基于源码说明 vLLM 中：

1. 请求进入；
2. 请求对象创建；
3. scheduler 入队；
4. schedule；
5. model runner 执行；
6. prefill/decode；
7. KV cache 更新；
8. logits/sampling；
9. 输出 token；
10. finish。

必须引用真实源码路径和函数。

如果 MindIE 源码可见，也需要给 MindIE 请求生命周期；如果不可见，则说明只能从配置/文档/日志推测。

---

# 4. Scheduler：吞吐和延迟的第一层控制器

必须讲：

## 4.1 Scheduler 的输入

- waiting requests；
- running requests；
- KV cache availability；
- max_num_seqs；
- max_num_batched_tokens；
- prefill/decode budget；
- LoRA / multi-modal 如果有；
- priority / preemption 如果有。

## 4.2 Scheduler 的输出

- scheduled reqs；
- num_scheduled_tokens；
- num_scheduled_reqs；
- blocks to allocate；
- preempted reqs；
- ignored reqs；
- encoder/decoder inputs；
- metadata for model runner。

## 4.3 `max-num-seqs`

必须解释：

```text
max-num-seqs 限制同时 active 的 sequence 数
```

它影响：

- decode batch 上限；
- graph bucket 可达范围；
- KV cache 占用；
- 高并发吞吐；
- tail latency。

结合 Case01：

```text
max-num-seqs=8
```

会使高并发 decode batch 卡在 8。

```text
max-num-seqs=128
```

允许更大 batch。

## 4.4 `max-num-batched-tokens`

必须解释它与 `max-num-seqs` 的区别：

```text
max-num-seqs 限制 sequence 数
max-num-batched-tokens 限制 token budget
```

prefill 更受 token budget 影响，decode 更受 sequence count 影响。

---

# 5. KV Cache：LLM Serving 的核心内存系统

必须讲：

1. KV cache 的数学意义；
2. prefill 写 KV；
3. decode 读历史 KV 并追加新 KV；
4. 为什么 KV cache 消耗 HBM；
5. block / page / slot；
6. free block / allocate block / append slot；
7. KV cache 与并发的关系；
8. KV cache 与 HBM bandwidth 的关系；
9. 为什么 decode 常常 memory-bound。

必须结合源码和配置说明。

---

# 6. Prefill vs Decode：两种完全不同的计算形态

必须讲清楚：

| 阶段 | 输入 | 计算特点 | 性能瓶颈 |
|---|---|---|---|
| Prefill | prompt tokens | 大矩阵、长序列 | compute / attention |
| Decode | 每请求 1 token | 小 batch、频繁 step | Host overhead / KV read / memory |

必须解释为什么：

```text
decode 每 token 都要经历 scheduler → model execute → sampling
```

所以小 batch 下 Host overhead 特别明显。

---

# 7. Graph Replay：为什么 FULL_DECODE_ONLY 能提升性能

这是重点章节。

必须讲：

## 7.1 eager / piecewise / full graph

解释三种路径：

```text
Eager:
  每个 op 动态执行

PIECEWISE:
  decode 被拆成多个子图

FULL:
  整个 decode step 被捕获为一个 graph replay
```

## 7.2 Graph bucket

解释：

```text
cudagraph_capture_sizes = [1,2,4,8,16,...]
```

不同 batch size 对应不同 graph。

## 7.3 Ascend 上的 cudagraph

解释：

- 在 vLLM 配置里仍叫 cudagraph；
- 在 Ascend 后端实际对应 ACLGraph / CANN graph / NPU graph replay；
- 需要基于源码确认类名。

## 7.4 FULL_DECODE_ONLY

解释：

- 只 capture decode；
- prefill 通常保持动态；
- decode shape 更稳定，适合 graph；
- 减少 launch/sync overhead。

## 7.5 为什么 stream 会减少

解释：

```text
piecewise 多子图、多 launch、多 stream
full graph replay 收敛执行路径
```

## 7.6 为什么 NOTIFY_WAIT / EVENT_WAIT 更明显

解释：

```text
graph 内部同步更集中
```

但判断瓶颈必须看 Overlap 是 Computing 还是 Free。

---

# 8. MindIE / ATB / atb-models：另一条推理执行路径

必须详细讲：

1. MindIE 是什么；
2. ATB 是什么；
3. atb-models 是什么；
4. 它们与 CANN 的关系；
5. 与 vLLM-Ascend 的差异；
6. 哪些能力在 MindIE 内部实现，哪些在 ATB；
7. 如果源码可见，必须引用文件；
8. 如果源码不可见，必须基于目录、动态库、配置、日志谨慎说明。

推荐图：

```text
MindIE Service
  ├── request serving
  ├── scheduler / batching
  ├── model executor
  └── sampling
        ↓
  atb-models
        ↓
  ATB operations
        ↓
  CANN runtime
        ↓
  Ascend NPU
```

必须说明：

```text
atb-models = 用 ATB 组合具体模型结构
ATB = Transformer 加速库
MindIE = 服务化推理引擎
```

---

# 9. Profiling：如何从 xperf 走到 msprof

必须讲：

## 9.1 xperf

回答：

```text
业务侧快不快
```

指标：

- QPS；
- Decode TPS；
- TPOT；
- E2E；
- P99；
- success rate。

## 9.2 CASE01_PROFILE

回答：

```text
走了哪条执行路径
```

字段：

- `num_scheduled_reqs`;
- `mode=FULL|PIECEWISE`;
- `path=eager|capture|replay`;
- graph bucket;
- padding size.

## 9.3 msprof application-level

回答：

```text
Host API / task / op / stream / AI Core
```

指标：

- `aclmdlRIExecuteAsync`;
- `ModelExecute`;
- `LaunchKernelV2`;
- `StreamSynchronize`;
- `EventSynchronize`;
- `Task Duration`;
- `Task Wait`;
- `AI Core Busy`;
- `HBM Read`;
- Timeline stream。

## 9.4 msprof sys-devices

回答：

```text
设备级利用率趋势
```

适合 MindIE daemon。

必须说明局限：

```text
没有 kernel name / task wait / graph replay / host API
```

## 9.5 torch profiler

解释适用边界：

- vLLM/PyTorch 可用；
- MindIE/ATB 服务基本不可用。

---

# 10. 如何读 AI Core Busy / HBM / Task Wait / Overlap

必须单独成章，详细解释。

## 10.1 AI Core Busy

写：

```text
AI Core Busy Ratio ≈ AI_CORE busy time / profile window
```

解释和 npu-smi 的差异。

## 10.2 HBM Read/Write

解释：

- 总量；
- 每秒；
- per-token；
- per-replay；
- 为什么总量更高可能只是吞吐更高。

## 10.3 Task Duration

当前 task 执行时间。

## 10.4 Task Wait

写公式：

```text
Task Wait = 当前 task start - 上一个 task start - 上一个 task duration
```

解释它不是算子内部执行时间。

## 10.5 Overlap

解释：

- Computing；
- Communication；
- Communication(Not Overlap)；
- Free。

## 10.6 NOTIFY_WAIT

解释同步与瓶颈判断。

---

# 11. Case01：vLLM-Ascend Graph 与 max-num-seqs 性能定位

必须完整复盘 Case01。

## 11.1 实验配置

表格：

| test_id | 引擎 | 配置 |
|---|---|---|
| 113621 | vLLM | baseline |
| 121746 | vLLM | FULL_DECODE_ONLY, max-num-seqs=8 |
| 141724 | vLLM | FULL_DECODE_ONLY, max-num-seqs=128 |
| MindIE | MindIE | maxBatchSize=4 |

## 11.2 Q03：为什么 graph 提升 14%

必须写证据链：

```text
batch 分布相同
dispatch 从 PIECEWISE 到 FULL
RIExecute 次数下降
ModelExecute 次数下降
StreamSync 次数下降
AI Core Busy 提升
TPS 提升
```

## 11.3 Q07：max-num-seqs 的主路径

高并发：

```text
max-num-seqs=8 限制 batch
max-num-seqs=128 允许更大 batch
```

## 11.4 C=8 额外收益

必须写谨慎结论：

```text
现象已证实，根因未闭合
```

并写已知：

```text
replay/s +89%
平均 replay 间隔 92.5ms → 48.8ms
AI_CORE/replay 下降 16%
Attention p50 下降
sync/token 更高
```

不能写：

```text
一定是 HBM 优化
一定是 workspace
```

## 11.5 MindIE 对照边界

说明：

```text
MindIE 目前只能做 xperf + sys-devices / npu-smi 设备级对照
不能做 kernel-level 归因
```

---

# 12. 工程调优方法论

必须给出可执行方法：

## 12.1 如果 Decode TPS 低

检查：

1. batch 分布；
2. max-num-seqs；
3. graph dispatch；
4. AI Core Busy；
5. Free；
6. Host API count；
7. sampling；
8. KV cache。

## 12.2 如果 AI Core Busy 低

可能：

- batch 小；
- Host launch 碎；
- graph 未生效；
- 请求供给不足；
- sync 多；
- memory-bound。

## 12.3 如果 HBM Read 高

要归一化：

```text
HBM/token
HBM/replay
HBM/s
```

## 12.4 如果 Task Wait 大

不能直接说算子慢。

## 12.5 如果 stream 变少

不等于并行度下降。

---

# 13. 总结

总结必须包含：

1. LLM serving 的性能瓶颈来自多层；
2. Scheduler / KV / Graph 是核心；
3. vLLM-Ascend 和 MindIE 是两条不同软件栈；
4. Graph replay 的价值在于降低 Host overhead；
5. max-num-seqs 是 decode batch 上限控制器；
6. Profile 必须分层读；
7. MindIE daemon profile 有工具边界；
8. 性能结论必须基于归一化指标和证据链。

---

# 6. 必须使用的 Case01 数据

如果仓库里已有报告，必须引用真实文件。  
优先搜索：

```bash
find . -iname "*report*.md"
find . -path "*case01*" -type f
grep -Rni "113621" .
grep -Rni "121746" .
grep -Rni "141724" .
```

必须使用以下数据，如果仓库中有更准确版本，以仓库为准。

## 6.1 xperf

| 配置 | Decode TPS | TPOT |
|---|---:|---:|
| 113621 | 86.78 | 0.0641 |
| 121746 | 99.25 | 0.0576 |
| 141724 | 145.33 | 0.0367 |
| MindIE | 126.89 | 0.0787 |

## 6.2 msprof

| 指标 | 113621 | 121746 | 141724 |
|---|---:|---:|---:|
| AI_CORE busy | 7.62s | 9.63s | 15.46s |
| Busy Ratio | 25% | 31% | 50% |
| MatMul 次数 | 46,922 | 59,564 | 102,165 |
| Attention 次数 | 11,581 | 14,789 | 25,367 |
| Stream 数 | 38 | 2 | 2 |
| RIExecute 次数 | 9,611 | 326 | 624 |
| ModelExecute 次数 | 9,754 | 333 | 630 |

## 6.3 API

| API | 113621 | 121746 | 141724 |
|---|---:|---:|---:|
| aclmdlRIExecuteAsync | 234ms / 9611 | 10ms / 326 | 17ms / 624 |
| ModelExecute | 167ms / 9754 | 7ms / 333 | 12ms / 630 |
| EventSynchronize | 241ms / 700 | 458ms / 888 | 4282ms / 1540 |
| StreamSynchronize | 199ms / 9754 | 26ms / 333 | 2622ms / 630 |
| LaunchKernelV2 | 565ms / 73545 | 555ms / 57427 | 825ms / 67956 |

## 6.4 C=8 归一化

| 指标 | 121746 | 141724 |
|---|---:|---:|
| Decode TPS | 99.25 | 145.33 |
| replay/s | 10.8 | 20.5 |
| AI_CORE busy/token | 3.31ms | 3.58ms |
| HBM Read/token | 496MB | 572MB |
| AI_CORE busy/replay | 30.4ms | 25.4ms |
| HBM Read/replay | 4.46GB | 4.06GB |
| 平均 replay 间隔 | 92.5ms | 48.8ms |
| Attention duration p50 | 33.7µs | 21.3µs |
| Attention wait p50 | 768µs | 2.1µs |

---

# 7. 必须包含的图示

文章必须包含 ASCII 图或 Mermaid 图。

如果使用 Mermaid，格式如下：

````markdown
```mermaid
flowchart TD
    A[Request] --> B[Scheduler]
    B --> C[Prefill/Decode Batch]
    C --> D[Model Runner]
    D --> E[KV Cache]
    D --> F[CANN Runtime]
    F --> G[Ascend NPU]
```
````

必须至少包含：

1. LLM Serving 总架构图；
2. vLLM-Ascend 调用链；
3. MindIE / ATB 调用链；
4. Request lifecycle；
5. Prefill vs Decode；
6. Graph capture/replay；
7. Profile 三层模型；
8. Case01 证据链。

---

# 8. 写作风格要求

## 8.1 风格

要求：

- 专业；
- 深入；
- 工程化；
- 不营销；
- 不吹嘘；
- 不模糊；
- 不过度推断。

参考风格：

- Google SRE / Systems blog；
- Meta Engineering；
- NVIDIA technical blog；
- vLLM technical report；
- TensorRT-LLM blog；
- PyTorch engineering notes。

## 8.2 每章要有“本章小结”

每章末尾加：

```markdown
**本章小结**：
- xxx
- xxx
- xxx
```

## 8.3 遇到不确定结论必须写边界

例如：

```markdown
需要注意的是，当前 MindIE 侧缺少 application-level msprof，因此不能将其设备级利用率直接归因到某个 kernel 或 graph 执行策略。本文只将其作为设备级对照。
```

---

# 9. 禁止事项

禁止：

1. 编造源码路径；
2. 编造函数名；
3. 编造 MindIE 内部机制；
4. 把 sys-devices profile 当成 application-level profile；
5. 把 HBM Read/s 高直接解释为更快原因；
6. 把 Task Wait 解释为算子执行时间；
7. 把 stream 数少解释为并行度一定下降；
8. 把 `max-num-seqs` 只解释成显存参数；
9. 不看源码直接写大纲；
10. 写“可能、应该、大概”但不给验证方式；
11. 忽略 profile 窗口对齐问题；
12. 将 C=8 的 121746 → 141724 额外收益强行闭合。

---

# 10. 生成流程要求

AI coding 工具必须按以下流程工作。

## Step 1：源码扫描

先生成：

```text
docs/source_index_for_article.md
```

不能跳过。

## Step 2：文章草稿

生成：

```text
docs/deep_dive_inference_frameworks_mindie_vllm_ascend_draft.md
```

草稿必须已经是完整正文，不是大纲。

## Step 3：自检

生成：

```text
docs/deep_dive_inference_frameworks_mindie_vllm_ascend_review.md
```

自检内容包括：

```markdown
# 自检报告

## 1. 是否引用了真实源码路径

## 2. 是否每个结论都有证据

## 3. 是否存在过度推断

## 4. MindIE 部分是否标注 profile 边界

## 5. Case01 数据是否准确

## 6. 图示是否完整

## 7. 哪些问题仍未闭合
```

## Step 4：最终文章

生成：

```text
docs/deep_dive_inference_frameworks_mindie_vllm_ascend.md
```

---

# 11. 质量门禁

最终文章必须满足：

| 项 | 要求 |
|---|---|
| 字数 | 不少于 20,000 中文字 |
| 源码引用 | 不少于 30 处真实文件/函数/类 |
| 表格 | 不少于 8 个 |
| 图示 | 不少于 8 个 |
| Case01 数据表 | 必须包含 |
| Profile 原理 | 必须包含 |
| MindIE 边界 | 必须说明 |
| 不确定性 | 必须明确 |
| 工程建议 | 必须可执行 |
| 禁止臆造 | 必须遵守 |

---

# 12. 推荐输出语气

使用如下语气：

```text
本文首先建立执行模型，然后从源码进入请求生命周期，再分析 scheduler、KV cache、graph replay 与 Ascend profiling，最后用 Case01 数据闭合性能因果链。
```

不要使用：

```text
众所周知
显然
一定是
毋庸置疑
```

除非已有证据。

---

# 13. 如果源码不足怎么办？

如果某部分源码不可见，必须这样处理：

```markdown
当前仓库未包含 MindIE scheduler 的实现，因此本文不能直接说明其内部 batch 选择策略。我们只能从配置项、运行日志、动态库依赖和设备级 profile 推断 MindIE 具备服务端 batching 与 ATB 执行路径。后续若能获取 MindIE application-level profile 或内部 profiling 日志，可进一步验证其 executor 与 kernel-level 行为。
```

不要为了完整性而编造。

---

# 14. 最终交付物

必须生成：

```text
docs/source_index_for_article.md
docs/deep_dive_inference_frameworks_mindie_vllm_ascend_draft.md
docs/deep_dive_inference_frameworks_mindie_vllm_ascend_review.md
docs/deep_dive_inference_frameworks_mindie_vllm_ascend.md
```

如果不能一次完成，必须至少完成：

```text
docs/source_index_for_article.md
```

并说明下一步需要继续生成哪一部分。

---

# 15. 给 AI coding 工具的第一条执行指令

你可以直接把下面这段作为第一条 prompt：

```text
请阅读 docs/ai_writer_instructions.md，并严格按照其中流程执行。第一步不要写文章，先扫描仓库源码，生成 docs/source_index_for_article.md。要求列出 Scheduler、KV Cache、Graph、vLLM-Ascend、MindIE/ATB、Profiling/Case01 六类源码索引。不得编造不存在的路径。完成 source index 后再等待我确认。
```

---

# 16. 给 AI coding 工具的第二条执行指令

当它生成 source index 后，你再发：

```text
基于 docs/source_index_for_article.md，开始生成完整技术文章草稿 docs/deep_dive_inference_frameworks_mindie_vllm_ascend_draft.md。注意这不是大纲，必须是完整正文。每章必须包含源码证据、运行时证据、解释和本章小结。必须覆盖 Scheduler、KV Cache、Prefill/Decode、Graph Replay、MindIE/ATB、CANN Profiling 和 Case01。不要回避不确定性，尤其是 MindIE msprof 边界和 121746→141724 的未闭合根因。
```

---

# 17. 给 AI coding 工具的第三条执行指令

草稿完成后：

```text
请对 docs/deep_dive_inference_frameworks_mindie_vllm_ascend_draft.md 做严格自检，生成 docs/deep_dive_inference_frameworks_mindie_vllm_ascend_review.md。重点检查：是否存在编造路径、是否有无证据结论、是否误读 Task Wait / HBM / AI Core Busy、是否过度解释 MindIE、是否把 sys-devices profile 当作 application-level profile、是否强行闭合 121746→141724 根因。
```

---

# 18. 给 AI coding 工具的第四条执行指令

自检后：

```text
请根据 review 修订草稿，生成最终文章 docs/deep_dive_inference_frameworks_mindie_vllm_ascend.md。要求文章具备对外发布质量，结构完整、证据链清晰、术语准确、结论边界明确。
```

---

# 19. 附：文章中必须体现的核心判断

最终文章必须体现以下判断：

## 19.1 关于 Graph

```text
FULL_DECODE_ONLY 的收益不是来自 batch 变大，而是来自 PIECEWISE → FULL graph replay 后 Host execute/sync 次数下降和 NPU 计算密度提升。
```

## 19.2 关于 max-num-seqs

```text
max-num-seqs 是 decode active sequence 上限控制器，不只是显存参数。高并发下它直接决定 decode batch 上限和 graph bucket 可达范围。
```

## 19.3 关于 121746 → 141724

```text
C=8 下的额外收益已被观测到。当前最强证据指向 replay 更密 + 单次 replay 略快，但为什么 max-num-seqs=128 导致这种 runtime 行为尚未完全闭合。
```

## 19.4 关于 HBM

```text
HBM Read/s 更高是高吞吐的伴随现象，必须归一化到 per-token 或 per-replay 后才能解释。
```

## 19.5 关于 Task Wait

```text
Task Wait 是相邻 task 之间的空档，不是当前算子的执行时间。
```

## 19.6 关于 MindIE

```text
MindIE 侧当前由于 daemon profile 限制，只能做 xperf + 设备级利用率对照，不能做 kernel-level 强归因，除非获得 application-level profile 或 ATB/MindIE 内部 profiling。
```

---

# 20. 最后提醒

这篇文章的价值不在于“写得很长”，而在于：

```text
每一个结论都能从源码、日志或 profile 数据中找到依据。
```

如果一个结论无法验证，就要明确写出：

```text
尚未闭合，需要进一步验证。
```

这才是专业工程技术文章的标准。

---

## 你可以如何使用这份指导文档

建议实际执行顺序：

```bash
mkdir -p docs
vim docs/ai_writer_instructions.md
# 粘贴本文档
```

然后对 AI coding 工具说：

```text
请阅读 docs/ai_writer_instructions.md，严格执行 Step 1，只生成 source_index_for_article.md，不要写正文。
```

等它生成索引后，你先人工检查：

1. 路径是否真实；
2. 类/函数是否存在；
3. MindIE 部分是否过度推断；
4. vLLM-Ascend graph 相关路径是否完整；
5. Case01 报告是否找到了。

确认后再让它进入正文生成。
