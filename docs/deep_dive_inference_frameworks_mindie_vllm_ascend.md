# 大模型推理引擎原理与实战：vLLM、vLLM-Ascend 与 MindIE 集大成

> **副标题**：从请求生命周期、调度、KV Cache、Graph Replay 到 NPU 芯片执行与 Profiling 的全栈深潜，并给出选型、扩展研究与专家成长路径。
>
> **定位**：本文是仓库的「主干文章」，把 [`deep_dive_mindie_inference_stack_and_profiling.md`](deep_dive_mindie_inference_stack_and_profiling.md)（MindIE 专题）、Case01 实战（[`05_cases/case01_qwen3_8b_dense/`](../05_cases/case01_qwen3_8b_dense/)）与 vLLM/vLLM-Ascend/MindIE 三套源码统一起来，形成一条「原理 → 机制 → 芯片 → Profile → 选型 → 扩展」的完整链路。
>
> **证据原则**：每个机制性结论尽量给出**源码证据**（真实文件/类/函数，见 [`source_index_for_article.md`](source_index_for_article.md)）或**运行时证据**（xperf / msprof / 日志）。凡推断处显式标注「待验证 / 边界」。本文不臆造 MindIE/ATB 内部不可见实现。
>
> **环境锚点**：除非特别说明，性能数据均来自 Case01：Qwen3-8B Dense / Atlas 800I A2 / Ascend 910B4 / 32GB HBM / TP=1 / workload `i20-o10`。
>
> **推理全链路 Debug**：若需通过日志彻底理解 prefill/decode/KV cache/tokenizer/embedding，见 [`inference_trace_guide.md`](inference_trace_guide.md)（`VLLM_INFERENCE_TRACE=1` + `scripts/inference_trace/`）。

---

## 如何阅读本文（能力地图）

本文按「专家能力」组织，而非按工具罗列。下表是阅读路线，你可以从任一 Part 切入：

| Part | 内容 | 对应专家能力 | 难度 |
|---|---|---|---|
| **I 原理基座** | 为什么 serving ≠ forward；Roofline；软件栈全景 | 现象解释、第一性原理 | ★★ |
| **II 框架机制** | 生命周期 / Scheduler / KV Cache / Prefill·Decode / Graph / 算子（源码级） | 框架机制、算子理解 | ★★★★ |
| **III 芯片与驱动** | Ascend NPU 执行模型、CANN/ACL/GE/HCCL、NV 对照 | 芯片理解 | ★★★★★ |
| **IV Profiling** | 三层执行模型、分层方法论、指标读法、MindIE 边界 | Profile 分析 | ★★★★ |
| **V Case 实战** | Case01 证据闭环（graph / max-num-seqs / MindIE 平台化） | 根因分析、优化闭环 | ★★★★ |
| **VI 选型** | 机制 + 性能 + 工程 + 生态的决策框架 | 架构决策 | ★★★ |
| **VII 扩展研究** | MoE、多模态、量化、并行/PD 分离、投机解码、前沿 | 研究纵深 | ★★★★★ |
| **VIII 成为专家** | 知识地图、学习路径、速查表 | 元能力 | ★★ |

全文核心判断（先给结论，后文逐一论证）：

1. **LLM serving 的性能瓶颈是分层的**：Workload → Scheduler → Graph → Memory/KV → Kernel → Chip，任何单层归因都可能误判。
2. **vLLM-Ascend 与 MindIE 是两条不同的软件栈，不是同一引擎的两种配置**：前者是「vLLM 内核 + Ascend 平台插件」，后者是「华为自研 C++ 服务 + ATB 加速库」。它们的调度旋钮、Graph 机制、可观测性模型都不同。
3. **Graph Replay 的价值在于降低 Host 开销、提升 NPU 计算密度**，而不是放大 batch（Case01 已闭合）。
4. **`max-num-seqs` / `maxBatchSize` 是 decode batch 上限控制器**，不是单纯显存参数。
5. **Profile 必须分层读、指标必须归一化**，否则 `Task Wait`、`HBM Read/s`、`stream 数` 都会骗人。
6. **选型不存在「谁更好」，只存在「在你的 workload + 模型 + SLA + 生态约束下谁更合适」**。

---

# Part I · 原理基座

## 1. 为什么 LLM Serving 不只是 `model.forward`

很多人对「推理」的第一印象停留在：

```python
output = model.forward(input_ids)   # 离线、一次性、静态 shape
```

但在线 serving 的真实形态是一个**永不停止的、动态拼批的 token 工厂**：

```text
请求 1: ████░░░░░░  (prefill done, decoding)
请求 2: ██░░░░░░░░  (decoding)
请求 3: ░░░░░░░░░░  (just arrived, waiting prefill)
请求 4: ███████░░░  (decoding, almost done)
              ↑ 每个 engine step 都要重新决定：这一拍谁上车、谁下车、谁排队
```

它和 `model.forward` 的本质区别有六点，每一点都对应后文一个章节：

| 维度 | 离线 `forward` | 在线 serving | 本文对应章 |
|---|---|---|---|
| **请求到达** | 一次性、批量已知 | 持续到达、不可预测 | §4 生命周期 |
| **拼批** | 静态 batch | continuous batching（每步重组） | §5 Scheduler |
| **历史状态** | 无 | KV Cache 必须跨 step 保留 | §6 KV Cache |
| **计算形态** | 单一 | prefill（大矩阵） + decode（瘦长） 交织 | §7 |
| **执行方式** | eager 即可 | 需 Graph 降低 host overhead | §8 Graph |
| **指标** | 总耗时 | TTFT / TPOT / ITL / 吞吐 / P99 的 tradeoff | §13 Profiling |

### 1.1 Prefill 与 Decode：一次请求的两副面孔

一次请求 = 一段 **prefill** + 若干步 **decode**：

```text
Prompt: "解释一下注意力机制"   (假设 8 tokens)
        │
        ├─ Prefill：8 个 token 一次性进 attention/MLP，算出 8 份 KV 并写入 KV Cache，
        │           产出第 1 个 token。  → 大矩阵、compute 密集、算术强度高
        │
        └─ Decode：每次只喂 1 个新 token，读取全部历史 KV，产出下 1 个 token，循环 N 次。
                    → 瘦长矩阵（M=batch 很小）、访存密集、算术强度低
```

这个差异是整篇文章的物理基础：

- **Prefill 是 compute-bound**：`[seq_len, hidden] × [hidden, hidden]`，FLOPs 大，容易喂饱 AI Core / Tensor Core。
- **Decode 是 memory-bound + host-bound**：每步 `M≈batch` 很小，权重和 KV 的搬运主导，单步 NPU 工作量小，于是 **host 调度/launch/sync 的固定开销占比被放大**——这正是 Graph Replay 在 decode 阶段收益巨大的根因（§8、§16）。

### 1.2 Continuous Batching：吞吐的发动机

传统 static batching 必须等一批请求全部结束才能换下一批，导致「长请求拖死短请求」。vLLM 引入的 **continuous batching**（也叫 in-flight batching）在**每个 engine step** 重新组批：完成的请求立刻让位，新请求随时上车。

在 vLLM v1 中，这一逻辑收敛到一个统一的 `schedule()`：它不再区分「prefill batch」「decode batch」，而是用**统一 token budget** 把 running 与 waiting 请求混合在一拍里调度（§5）。

**源码证据**：`Scheduler.schedule()`（`src/vllm/vllm/v1/core/sched/scheduler.py` ~L339）的注释明确指出 v1 不分 prefill/decode 阶段；每个请求被分配 token 使 `num_computed_tokens` 追上 `num_tokens_with_spec`。

### 1.3 三个核心指标，三种 tradeoff

| 指标 | 定义 | 主要受谁影响 | tradeoff |
|---|---|---|---|
| **TTFT** | Time To First Token，首 token 延迟 | prefill 计算 + 排队 | 增大 batch 提吞吐 → TTFT 变差 |
| **TPOT / ITL** | 每个后续 token 的间隔 | decode step 时间 + 排队 | batch 越大单步越久，但每 token 摊薄 |
| **吞吐 (TPS)** | 系统每秒产出 token | batch × (1/step 时间) | 高吞吐常以尾延迟为代价 |

记住一句话：**吞吐和延迟是一对矛盾，调度器就是这对矛盾的仲裁者。** 这就是为什么 §5 把 Scheduler 称为「第一层控制器」。

**本章小结**：
- Serving 的本质是动态拼批的 token 工厂，而非一次性 forward。
- Prefill compute-bound、Decode memory/host-bound，是后续所有优化的物理起点。
- TTFT/TPOT/吞吐三角形互相牵制，Scheduler 是仲裁者。

---

## 2. 推理性能的第一性原理：Roofline 与算术强度

要成为 engine 专家，必须能在看到任何性能数字时，下意识地问：**「这是 compute-bound 还是 memory-bound？我离 roofline 还有多远？」**

### 2.1 Roofline 模型

任何 kernel 的可达性能受两条线封顶：

```text
性能 (FLOP/s)
  ▲
  │           ┌──────────────  峰值算力 (compute roof)
  │          /
  │         /  ← 屋顶拐点 = 峰值算力 / 峰值带宽
  │        /
  │       /  斜线 = 带宽 × 算术强度 (memory roof)
  │      /
  └─────┴──────────────────────►  算术强度 (FLOP / Byte)
```

- **算术强度 (Arithmetic Intensity, AI)** = 计算量 (FLOP) / 访存量 (Byte)。
- AI 低于拐点 → **memory-bound**，提升带宽利用或减少访存才有用。
- AI 高于拐点 → **compute-bound**，提升算力利用（更大矩阵、Tensor Core/Cube 利用率）才有用。

### 2.2 把 LLM 套进 Roofline

以 decode 单步为例，估算一层 Linear（`hidden=H`，权重 `H×H`，batch=`B`）：

- FLOP ≈ `2 · B · H · H`
- 权重访存 ≈ `H · H · dtype_bytes`（每步都要把权重从 HBM 读一遍）
- AI ≈ `2 · B · H · H / (H · H · bytes) = 2B / bytes`

**关键洞察**：decode 的算术强度**只正比于 batch B**。B=1 时 AI 极低（深度 memory-bound）；B 增大，AI 线性升高，逐渐向 compute roof 靠拢。这从第一性原理解释了 §16 的核心现象：

> **增大 decode batch（提高 `max-num-seqs` 并命中更大 graph bucket）→ 算术强度上升 → NPU 计算密度（AI Core Busy）上升 → Decode TPS 上升。**

而 KV Cache 的读取在 decode 中同样是纯访存：每步要把所有历史 KV 从 HBM 读进来做 attention，这部分 AI 也很低，是 decode memory-bound 的另一半来源（§6）。

### 2.3 三个固定开销维度

除了 compute/memory，serving 还有第三类瓶颈——**固定开销（fixed overhead）**，它不随计算量缩放，在小 batch decode 下尤其致命：

| 固定开销 | 来源 | 优化手段 |
|---|---|---|
| **Host launch** | 每个 kernel 都要 CPU 下发（ACL/CUDA API） | Graph Replay 把成百上千次 launch 收敛成 1 次 |
| **Host-Device sync** | `StreamSynchronize` / `EventSynchronize` | 异步调度、减少同步点 |
| **Python/调度开销** | scheduler、sampling、序列化 | C++ 化、overlap、persistent batch |

Case01 中 `113621 → 121746` 的 14% 提升，本质就是把第一、二类固定开销砍掉 96%（§16.1）。

**本章小结**：
- 一切性能问题先归类：compute-bound / memory-bound / overhead-bound。
- Decode 的算术强度 ∝ batch，这是「大 batch 提吞吐」的物理根据。
- 小 batch decode 下，host 固定开销占比被放大，是 Graph 的用武之地。

---

## 3. Ascend LLM 推理软件栈全景

### 3.1 两条软件栈，一块芯片

同一块 Ascend NPU 上，本文涉及的两条执行栈在「服务层 / 模型层 / 加速层」完全不同，只在 CANN 以下收敛：

```text
        ┌─────────────────────────┐        ┌─────────────────────────┐
        │   vLLM-Ascend 栈         │        │   MindIE 栈              │
        ├─────────────────────────┤        ├─────────────────────────┤
 服务层 │ vLLM API server (Python) │        │ mindieservice_daemon(C++)│
        │ AsyncLLM / EngineCore    │        │ LlmEngine / Scheduler(C++)│
 调度层 │ Scheduler (Python, v1)   │        │ Scheduler::Schedule(C++) │
 模型层 │ NPUModelRunner           │        │ Python Generator/Plugin  │
        │ (继承 GPUModelRunner)    │        │ → ATBModelWrapper        │
 加速层 │ torch_npu + ACLGraph     │        │ atb_llm → ATB graph      │
        └───────────┬─────────────┘        └───────────┬─────────────┘
                    └──────────────┬───────────────────┘
                                   ▼
                    CANN: ACL / Runtime / GE / TBE / HCCL
                                   ▼
                    Ascend NPU (AI Core: Cube+Vector / HBM / DMA)
```

### 3.2 组件定义（一句话讲清谁是谁）

| 组件 | 定位 | 类比（NV 世界） | 源码/落点 |
|---|---|---|---|
| **vLLM** | 通用推理引擎内核（调度/KV/采样/graph 抽象） | — | `src/vllm/vllm/v1/` |
| **vLLM-Ascend** | vLLM 的 Ascend 平台插件（OOT platform plugin） | 类似 vLLM-ROCm | `src/vllm-ascend/vllm_ascend/` |
| **MindIE** | 华为自研服务化推理引擎（C++ 服务 + Python 执行） | TensorRT-LLM + Triton | `src/MindIE-LLM/` |
| **atb-models (atb_llm)** | 用 ATB 算子拼出具体模型结构 | TensorRT-LLM 的模型定义 | `src/MindIE-LLM/examples/atb_models/` |
| **ATB** | Ascend Transformer 加速库（融合算子/图） | cuBLAS+FlashAttn+融合 kernel | 动态库（`ATB_SPEED_HOME_PATH`） |
| **torch_npu** | PyTorch 的 Ascend 后端 | PyTorch CUDA 后端 | 依赖库 |
| **CANN** | Ascend 计算软件栈（编译+运行时） | CUDA Toolkit | 安装栈 |
| **ACL** | Ascend Computing Language，运行时 API | CUDA Runtime API | CANN 内 |
| **GE** | Graph Engine，图编译/执行 | 类似 CUDA Graph + XLA | CANN 内 |
| **HCCL** | 集合通信库 | NCCL | CANN 内 |
| **AI Core** | NPU 计算核（Cube 矩阵 + Vector 向量） | SM（Tensor Core + CUDA Core） | 芯片 |

### 3.3 一个心智模型：插件 vs 自研

理解两栈差异的关键心智模型：

- **vLLM-Ascend 是"借壳"**：它复用 vLLM 的全部调度/KV/采样/生命周期逻辑（Python），只在「平台、worker、model runner、attention backend、custom op、graph wrapper、通信」这些**硬件相关接缝**处替换实现。所以理解它 = 理解 vLLM + 理解 Ascend 替换点。
  - **证据**：`NPUModelRunner` 直接 `继承 GPUModelRunner`（`worker/model_runner_v1.py` ~L222）；通过 `entry_points["vllm.platform_plugins"]` 注册（`setup.py` ~L521）。
- **MindIE 是"自研"**：从 HTTP 服务到调度全是华为自己的 C++ 代码，模型执行下沉到 ATB。它的可观测性、调度语义、graph 机制都自成一套，**不能用 vLLM 的概念硬套**。
  - **证据**：`Scheduler::Schedule`（`src/MindIE-LLM/src/scheduler/scheduler.cpp`）、`ATBModelWrapper` 构造 `atb_llm.runner.ModelRunner`（见 source index）。

这个区别决定了后文所有「差异」「选型」「profiling 边界」的讨论。

**本章小结**：
- vLLM-Ascend = vLLM 内核 + Ascend 平台插件（借壳）；MindIE = 华为自研 C++ 服务 + ATB（自研）。
- 两栈只在 CANN 以下收敛到同一块芯片。
- 「借壳 vs 自研」是理解二者一切差异的总钥匙。

---

# Part II · 框架机制逐层解剖（源码级）

## 4. 一次请求的完整生命周期

### 4.1 vLLM v1：EngineCore.step() 主循环

vLLM v1 的引擎核心是一个干净的四步循环。**源码证据**：`EngineCore.step()`（`src/vllm/vllm/v1/engine/core.py` ~L378）：

```text
EngineCore.step():
  1. scheduler.schedule()        → SchedulerOutput（这一拍谁上车、各调度几个 token、block 分配）
  2. executor.execute_model()    → 前向（worker 上的 NPUModelRunner.execute_model）
  3. executor.sample_tokens()    → 采样（v1 把 forward 与 sample 拆成两段 RPC）
  4. scheduler.update_from_output() → 写回 sampled token、判断 finish、产出 EngineCoreOutputs
```

完整链路（含 API 层）：

```mermaid
flowchart TD
  A["HTTP / OpenAI API"] --> B["AsyncLLM.add_request L288"]
  B --> C["InputProcessor.process_inputs L187<br/>(tokenize → EngineCoreRequest)"]
  C --> D["EngineCore.add_request L291<br/>→ Scheduler.add_request L1722 (入 waiting 队列)"]
  D --> E["EngineCore.step L378 循环"]
  E --> F["Scheduler.schedule L339<br/>→ SchedulerOutput"]
  F --> G["Executor.execute_model L210<br/>→ NPUModelRunner.execute_model"]
  G --> H["Executor.sample_tokens L230<br/>→ Sampler.forward"]
  H --> I["Scheduler.update_from_output L1292<br/>→ EngineCoreOutputs"]
  I --> J["OutputProcessor → RequestOutput → 流式返回"]
  I -->|未完成| E
```

几个值得专家注意的设计点：

1. **persistent batch / input_batch**：worker 侧维护一个常驻 batch 状态 `InputBatch`，每步用 `SchedulerOutput` 做增量更新（`GPUModelRunner._update_states()` ~L1019），避免每步重建张量。这是 vLLM 高吞吐的工程基石。
2. **forward 与 sample 分离**：v1 把 `execute_model` 和 `sample_tokens` 拆成两次（`Executor` ~L210/~L230），便于 async scheduling 与流水线重叠。
3. **SchedulerOutput 是契约**：调度器与 worker 之间唯一的数据契约（`output.py` ~L179），包含每请求 token 数、新/旧请求差量（`NewRequestData`/`CachedRequestData`）、block、spec/encoder 元数据等。读懂它就读懂了「调度器到底告诉了 NPU 什么」。

### 4.2 vLLM-Ascend：在哪些接缝替换

同样的循环，在 Ascend 上只有「执行」部分被换掉：

- `Executor.execute_model` 最终调用 `NPUWorker.execute_model`（`worker/worker.py` ~L363）→ `NPUModelRunner.execute_model`（`model_runner_v1.py` ~L1138）。
- `NPUModelRunner` 继承 `GPUModelRunner`，复用 `_update_states`/`_prepare_inputs` 主体，只重写 NPU 相关：attn metadata 构建（`_build_attn_group_metadata` ~L2160）、ACL graph 分发、KV tensor 分配（`initialize_kv_cache_tensors` ~L2659）。
- 平台在启动时通过 `NPUPlatform.check_and_update_config`（`platform.py` ~L286）注入 worker 类、attention backend、graph mode。

**结论**：vLLM-Ascend 的请求生命周期与 vLLM **完全一致**，差异都在 worker 以下。这意味着 §5 调度、§6 KV 逻辑层、§13 的「业务层方法论」对两者通用。

### 4.3 MindIE：多进程、多语言链路

MindIE 的生命周期是另一套（详见 [`deep_dive_mindie_inference_stack_and_profiling.md`](deep_dive_mindie_inference_stack_and_profiling.md) §3）。一次 decode step：

```text
[1] C++ Scheduler::Schedule()      选出 decode batch（≤ maxBatchSize），记 queueWaitTime
[2] Engine 下发 batch 到 Python worker
[3] Generator.generate_token()     PluginManager: preprocess → forward → sample → postprocess
[4] GeneratorTorch.forward() → ATBModelWrapper.forward_tensor()
[5] atb_llm: prepareInputs → operatorExecute（ATB graph）
[6] CANN launch on NPU
[7] sample → token 回 C++ Endpoint → 流式返回
```

**关键差异**：MindIE 的瓶颈可能落在 C++ scheduler queue、Python 胶水层、ATB kernel 或 NPU 任一环节，**且跨进程跨语言**。这直接导致 §15 的 profiling 边界问题——`msprof --application` 不能像 vLLM 那样 attach 到单一进程。

**本章小结**：
- vLLM v1 = `schedule → execute → sample → update` 四步干净循环，`SchedulerOutput` 是调度器与 worker 的唯一契约。
- vLLM-Ascend 复用整条生命周期，只换 worker 以下；所以业务层分析方法论通用。
- MindIE 是多进程多语言链路，瓶颈定位本质更难，需专门的 profiling 策略。

---

## 5. Scheduler：吞吐与延迟的第一层控制器

Scheduler 决定每个 engine step「谁上车、各跑几个 token」，是吞吐/延迟矛盾的仲裁者。

### 5.1 vLLM v1：统一 token budget

**输入**（`Scheduler.__init__` ~L106）：

- `max_num_running_reqs` ← 配置 `max_num_seqs`：同时处于 running 的请求上限。
- `max_num_scheduled_tokens` ← 配置 `max_num_batched_tokens`：每步可调度的 token 预算。
- `enable_chunked_prefill`：是否允许把长 prefill 拆到多步。

**调度逻辑**（`schedule()` ~L339）的精髓——一段伪代码概括：

```text
token_budget = max_num_scheduled_tokens
for req in running + waiting:
    if len(running) == max_num_running_reqs: break        # max_num_seqs 卡 running 上限 (L559)
    num_new = min(req.剩余 token, token_budget)            # token 预算裁剪 (L661-671)
    if not chunked_prefill and prompt > token_budget: break
    allocate KV slots; token_budget -= num_new
assert scheduled_tokens <= max_num_scheduled_tokens        # (L831-834)
assert running_reqs   <= max_num_running_reqs
```

两个旋钮的分工，是面试与调参常考点：

| 旋钮 | 限制对象 | 主要影响 | 谁更敏感 |
|---|---|---|---|
| `max_num_seqs` | running **请求数** | decode batch 上限、graph bucket 可达范围、KV 占用 | **Decode** |
| `max_num_batched_tokens` | 每步 **token 数** | prefill 切块大小、TTFT、单步时长 | **Prefill** |

> **直觉**：decode 每请求每步只产 1 token，所以 decode batch ≈ running 请求数 → 受 `max_num_seqs` 封顶；prefill 一次吃很多 token → 受 `max_num_batched_tokens` 封顶。Case01 中 `max-num-seqs=8 → 128` 正是放开 decode batch 上限（§16.2）。

### 5.2 Chunked Prefill：把长 prefill 切碎喂

`enable_chunked_prefill`（`config/scheduler.py` ~L83）允许把一个长 prompt 的 prefill 分摊到多个 step，与 decode 混在同一拍。好处：

- 避免一个超长 prefill 独占一整步、把所有 decode 请求的 TPOT 拉爆（head-of-line blocking）。
- 让 token budget 被更平滑地利用，提升整体 NPU 占用稳定性。

代价：prefill 被切碎后，单请求 TTFT 可能略升。这是 TTFT vs TPOT 的又一处 tradeoff。

### 5.3 MindIE：另一套调度旋钮

MindIE 不用 token budget，而是用 **batch size 上限**（`Scheduler::Schedule`，见 source index）：

```cpp
size_t batchSize = (pdPriorityType == PREFILL_FIRST)
    ? schedulerConfig_->maxPrefillBatchSize
    : schedulerConfig_->maxBatchSize;       // decode 用 maxBatchSize
```

| MindIE 旋钮 | 角色 | vLLM 类比 |
|---|---|---|
| `maxBatchSize` | decode batch 上限 | `max_num_seqs`（语义近似） |
| `maxPrefillBatchSize` | prefill batch 上限 | 近似 `max_num_seqs` 的 prefill 侧 |
| `maxQueueDelayMicroseconds` | 凑批等待窗口（µs） | 无直接对应（vLLM 用 token budget 自然成批） |

**Case01 关键事实**：MindIE 部署 `maxBatchSize=4`（默认 config 是 200），这是它 Decode TPS 平台化在 ~127 tokens/s 的机制根源（§16.4）。

### 5.4 一张对照表收束

| 维度 | vLLM/vLLM-Ascend | MindIE |
|---|---|---|
| 调度单位 | token budget（统一） | batch size 上限（分 PD） |
| decode 上限旋钮 | `max_num_seqs` | `maxBatchSize` |
| prefill 控制 | `max_num_batched_tokens` + chunked | `maxPrefillBatchSize` + queue delay |
| 凑批方式 | 每步自然混合 running/waiting | queue delay 主动 sleep 凑批 |
| 实现语言 | Python | C++ |

**本章小结**：
- vLLM v1 用统一 token budget 调度；`max_num_seqs` 管 decode、`max_num_batched_tokens` 管 prefill。
- Chunked prefill 是 TTFT/TPOT 平衡的关键开关。
- MindIE 用 `maxBatchSize`/`maxPrefillBatchSize`/`maxQueueDelay` 一套不同旋钮；`maxBatchSize=4` 是 Case01 平台化根因。

---

## 6. KV Cache：LLM Serving 的核心内存系统

### 6.1 为什么 KV Cache 是第一资源

Decode 时若不缓存历史 K/V，每生成一个 token 都要把整段历史重新过一遍 attention，复杂度 O(n²) 爆炸。KV Cache 把历史 K/V 存下来，decode 复杂度降到每步 O(n)。代价是它**吃 HBM**，且**吃得线性于 序列长度 × 并发数**：

```text
KV 显存 ≈ 2 (K,V) · layers · seq_len · num_kv_heads · head_size · dtype_bytes · 并发数
```

于是 KV 容量直接决定**最大并发**。这是「显存换吞吐」的核心战场。

### 6.2 PagedAttention：把 KV 当虚拟内存管理

vLLM 的招牌创新：像操作系统管理物理内存一样，把 KV Cache 切成固定大小的 **block（页）**，请求按需申请、用完归还，逻辑连续、物理离散，几乎消灭内部碎片。

**v1 源码结构**（注意：v1 **没有**旧版 `BlockManager`）：

| 层 | 类 | 职责 | 源码 |
|---|---|---|---|
| 分配器 | `KVCacheManager` | scheduler 侧申请/释放 slot | `kv_cache_manager.py` ~L106，`allocate_slots()` ~L218 |
| Block 池 | `BlockPool` | 持有全部 block、free queue、prefix-cache hash | `block_pool.py` ~L129，`get_new_blocks()` ~L320 |
| Block 元数据 | `KVCacheBlock` | `block_id`/`ref_cnt`/hash/free-list 链 | `kv_cache_utils.py` ~L110 |
| 多组协调 | `KVCacheCoordinator` | 多 KV group（如不同层类型）共享池 | `kv_cache_coordinator.py` ~L28 |

**Prefix Caching**：`BlockPool` 维护一个 hash → block 的映射，相同前缀（如 system prompt）的请求可**复用同一批 block**，`touch()` 增加引用计数。这对多轮对话、RAG 等共享前缀场景是巨大的省显存 + 省 prefill 算力的优化。

### 6.3 物理布局：block table 与 paged kernel

逻辑上请求看到连续序列，物理上由 **block table** 把逻辑位置映射到离散 block。attention kernel 必须能「按 block table 跳着读 KV」，这就是 paged attention kernel 的特殊之处。

vLLM 默认（GPU FlashAttention）KV 物理 shape（`flash_attn.py` get_kv_cache_shape ~L123）：

```text
(2, num_blocks, block_size, num_kv_heads, head_size)
 │                                                  
 └ K 和 V                                            
```

### 6.4 Ascend 上的 KV：相同抽象，不同物理与对齐

vLLM-Ascend **复用** `KVCacheManager`/`BlockPool` 这套逻辑层（因为它在 vLLM 内核里），只重写**物理分配**：

- KV 物理 shape：`AscendAttentionBackend.get_kv_cache_shape`（`attention_v1.py` ~L92）同为 `(2, num_blocks, block_size, num_kv_heads, head_size)`。
- 分配：`initialize_kv_cache_tensors`（`model_runner_v1.py` ~L2659）→ `_allocate_kv_cache_tensors`（~L2713）分配 per-layer int8 buffer，并对 K/V 做 **2 MiB 地址对齐**（`_align_memory` ~L2653）——这是为 **PD 分离（prefill/decode disaggregation）** 下 KV 传输服务的（§21）。
- block table：`NPUInputBatch` 用 `MultiGroupBlockTable` 管理（`npu_input_batch.py` ~L32）。
- 还有专门的 KV 重排 kernel `transpose_kv_cache_by_block`（`csrc/torch_binding.cpp` ~L879），用于把 KV 布局调成 Ascend kernel 偏好的形态。

> **专家提醒**：`block_size`（Ascend 上 Case01 MindIE 侧 `cacheBlockSize=128`）影响 paged attention 的访存粒度。block 太小→block table 长、寻址开销大；太大→内部碎片、prefix cache 命中粒度粗。这是 §17 选型/调优的一个旋钮。

### 6.5 MindIE 的 KV

MindIE C++ 侧 `BlockSpaceManager` + Python 侧 `KVCachePool`（`generator_torch.py` 的 `allocate_npu_kvcache()`，见 source index），`cacheBlockSize=128`。机制上与 paged 思路类似，但实现是华为自有、ATB 友好布局，**内部细节不可见**，分析时只能从配置和现象推断（边界见 §15）。

**本章小结**：
- KV Cache 容量 = 最大并发，是「显存换吞吐」的核心战场。
- PagedAttention 像 OS 管内存一样分页管理 KV，几乎消除碎片；prefix caching 复用共享前缀。
- vLLM-Ascend 复用 KV 逻辑层，只重写物理分配 + 2MiB 对齐（为 PD 分离）+ KV 重排 kernel。

---

## 7. Prefill vs Decode：两种计算形态的工程后果

把 §1.1 的物理差异落到工程：

| 维度 | Prefill | Decode |
|---|---|---|
| 输入 | 整段 prompt（多 token） | 每请求 1 token |
| 矩阵形状 | `[长, 宽]` 胖矩阵 | `[batch, 宽]` 瘦矩阵 |
| 瓶颈 | compute / attention | KV 访存 + host 固定开销 |
| batch 收益 | 本就大，收益有限 | **极大**（算术强度 ∝ batch） |
| Graph 收益 | 较小（shape 多变） | **极大**（shape 稳定、step 频繁） |
| Ascend attn 路径 | FIA（`npu_fused_infer_attention_score`） | PagedAttention（`_npu_paged_attention`，FULL_DECODE_ONLY 下） |

最后一行很关键：vLLM-Ascend 对 prefill 与 decode **走不同 attention kernel**——`forward_impl`（`attention_v1.py` ~L911）通过 `using_paged_attention()`（`attention/utils.py` ~L44）判断：**仅当 `CUDAGraphMode.FULL_DECODE_ONLY` 且 shape 在 `pa_shape_list` 中时才走 paged attention**，否则走 FIA。这解释了为什么 `FULL_DECODE_ONLY` 不只是「开 graph」，还**改变了 decode 的算子路径**（§8.4、§16）。

**这对 profiling 的含义**：分析 decode 慢，要看 paged attention / KV 读取；分析 prefill 慢（TTFT 高），要看 FIA 计算与排队。Case01 中 `i20-o10` 是短输入短输出，prefill 很轻，所以分析聚焦 decode（§16）。

**本章小结**：
- Prefill 胖矩阵 compute-bound，Decode 瘦矩阵 memory/host-bound。
- Decode 从大 batch 和 Graph 中获益远大于 prefill。
- vLLM-Ascend 在 `FULL_DECODE_ONLY` 下让 decode 走 paged attention kernel，graph 开关同时切换了算子路径。

---

## 8. Graph：CUDA Graph / ACL Graph / ATB Graph

这是 decode 优化的核心章节，也是 Case01 最强结论的来源。

### 8.1 为什么需要 Graph

回到 §2.3：decode 单步 NPU 工作量小，但每步要 launch 几十上百个 kernel、做多次 host-device sync。Eager 模式下，**CPU 下发速度可能跟不上 NPU 执行速度**，NPU 出现大量空泡（Free）。

Graph 的思路：**把一整个（或一段）forward 的 kernel 序列、依赖、参数地址一次性"录制"成图，之后每步只需一次 replay**，把成百次 launch + sync 收敛成一次。代价是图要求 shape 静态（所以要按 batch 分桶 capture）。

### 8.2 vLLM 的三种模式

**源码证据**：`CUDAGraphMode`（`src/vllm/vllm/config/compilation.py` ~L51）：

| 模式 | 含义 | 适用 |
|---|---|---|
| `NONE` | 全 eager | 调试、动态 shape 极强 |
| `PIECEWISE` | 把 forward 切成多个子图分别 capture（attention 等动态部分留 eager） | 兼容性好，prefill/decode 混合 |
| `FULL` | 整个 forward 一张图 | 极致 decode |
| `FULL_DECODE_ONLY` | `=(FULL, NONE)`：decode 走 FULL graph，mixed/prefill 不 capture | **decode 优化首选** |
| `FULL_AND_PIECEWISE` | decode FULL + 其余 PIECEWISE | 综合 |

注意 `FULL_DECODE_ONLY` 的定义 `decode_mode()=FULL, mixed_mode()=NONE`（~L63–67）——它精确表达了「只把稳定的 decode 路径做成 full graph」。

### 8.3 capture / dispatch / replay 三件套

```mermaid
flowchart LR
  A["cudagraph_capture_sizes<br/>[1,2,4,8,16,32,...]"] --> B["启动期 capture<br/>每个 size 录一张图"]
  B --> C["CudagraphDispatcher<br/>持有 (mode,batch)→graph keys"]
  D["每个 step: 实际 batch"] --> C
  C --> E["dispatch() 选 mode<br/>+ pad 到最近 bucket"]
  E -->|命中 FULL| F["graph.replay() 一次下发"]
  E -->|未命中| G["eager / piecewise"]
```

- **capture sizes**：`CompilationConfig.cudagraph_capture_sizes`（~L566），Case01 用 `[1,2,4,8,16,32,40,48,64,80,96,112,128]` 共 13 桶。
- **dispatch**：`CudagraphDispatcher.dispatch()`（`cudagraph_dispatcher.py` ~L252）每步根据实际 batch 选模式、pad 到最近的 capture 桶（如 batch=7 → pad 到 8）。
- **wrapper**：`CUDAGraphWrapper.__call__()` 首次 capture（`torch.cuda.graph()` ~L262），之后 `replay()`（~L352）。

**关键约束**：batch 必须能 pad 到某个 capture 桶才能命中 FULL graph。所以 `max_num_seqs=8` 时，即使配了 16/32/.../128 这些桶，decode batch 也永远到不了它们（§16.2 的核心机制）。

### 8.4 vLLM-Ascend：ACL Graph

Ascend 上没有 CUDA Graph，对应物是 **ACL Graph**（基于 `torch.npu.NPUGraph`）。vLLM-Ascend 用 `ACLGraphWrapper` 镜像 vLLM 的 wrapper 协议：

**源码证据**（`compilation/acl_graph.py`）：

- `ACLGraphWrapper.__call__`（~L106）：eager / capture（`torch.npu.graph`）/ replay（`entry.aclgraph.replay()`）三态分发，与 vLLM 协议一致。
- `ACLGraphEntry`（~L29）：每个 batch 桶一份，持有 `torch.npu.NPUGraph`、输出、输入地址。
- **full-graph 参数更新**：`set_graph_params`（~L275）+ `update_full_graph_params`（~L242）——这是 Ascend 特有的精妙点：full graph 的 attention 输入（FIA/PA 参数）在 **replay 前用侧流（side stream）更新**，使一张静态图能服务不同的 seq_len/block_table。这对应 Case01 msprof 里看到的 `RICaptureTaskUpdate*` / TaskUpdate 次数（§16.3）。
- 平台侧 `NPUPlatform.check_and_update_config`（`platform.py` ~L286）设置 graph mode，`get_static_graph_wrapper_cls`（~L594）返回 `ACLGraphWrapper`。

**FULL_DECODE_ONLY 在 Ascend 的双重效果**（§7 已铺垫）：它不仅把 decode 收敛成 graph replay，还通过 `using_paged_attention()` 把 decode attention 切到 `_npu_paged_attention` 路径。所以 Case01 `113621→121746` 的收益是「**graph replay 收敛 host 开销** + **算子路径切换**」的叠加。

### 8.5 MindIE：ATB graph（黑盒度更高）

MindIE 通过 ATB 预构建执行图，`execute_ascend_operator` 下发（见 MindIE 专题 §3.5）。它**不是** vLLM 同名的 cudagraph API，也没有 `PIECEWISE/FULL` 这种用户可见的 dispatch 日志。这是 §15 profiling 边界的根源：你能观测到 MindIE 的 `ModelExecute` 次数，但拿不到 vLLM 那样的 `path=replay` 计数。

### 8.6 三者对照

| 维度 | vLLM (GPU) | vLLM-Ascend | MindIE |
|---|---|---|---|
| Graph 原语 | `torch.cuda.graph` | `torch.npu.NPUGraph` | ATB 内建图 |
| 模式控制 | `CUDAGraphMode` | 同（复用 vLLM 枚举） | ATB 内部，不可见 |
| 分桶 | `cudagraph_capture_sizes` | 同 + Ascend 后处理 | 不可见 |
| 动态输入 | capture 时固定地址 | side-stream 更新 attn 参数 | 不可见 |
| 可观测 | dispatch 日志 + msprof | 同 | 仅 `ModelExecute` 计数 |

**本章小结**：
- Graph 把 decode 的成百次 launch+sync 收敛成一次 replay，是 decode 第一优化。
- vLLM 三模式，`FULL_DECODE_ONLY` 是 decode 首选；命中需 batch 能 pad 到 capture 桶。
- Ascend 用 `ACLGraphWrapper`+`torch.npu.NPUGraph` 镜像协议，并用 side-stream 更新 attn 参数；FULL_DECODE_ONLY 还会切换到 paged attention 算子路径。
- MindIE 的 ATB 图黑盒度高，profiling 不能照搬 vLLM。

---

## 9. 算子与后端：Attention、GEMM、量化

### 9.1 Attention backend 抽象（vLLM 的可插拔设计）

vLLM 把 attention 设计成可插拔后端，这是平台适配的关键接缝：

```text
Attention 层 (model_executor/layers/attention/attention.py L176)
   └ get_attn_backend() (v1/attention/selector.py L48)
        └ AttentionBackend (v1/attention/backend.py L46)
             ├ get_impl_cls()     → AttentionImpl（计算）
             ├ get_builder_cls()  → AttentionMetadataBuilder（元数据）
             └ get_kv_cache_shape() → 物理 KV 布局
```

vLLM-Ascend 通过 `get_attn_backend_cls`（`platform.py` ~L549）按模型类型返回：

| 模型类型 | Ascend backend | 底层算子 |
|---|---|---|
| 标准 GQA/MHA | `AscendAttentionBackend` | `npu_fused_infer_attention_score`（FIA） / `_npu_paged_attention`（PA） |
| DeepSeek MLA | `AscendMLABackend`（`mla_v1.py` ~L67） | `npu_fused_infer_attention_score_v2` |
| 稀疏 MLA (SFA) | `AscendSFABackend`（`sfa_v1.py` ~L68） | 稀疏 flash attention C++ kernel |

### 9.2 FIA vs PagedAttention：两条 decode 路径

回顾 §7/§8.4，vLLM-Ascend 的 attention 实现 `forward_impl`（~L911）在两条路径间选择：

- **FIA**（`forward_fused_infer_attention` ~L760）：`torch_npu.npu_fused_infer_attention_score`，通吃 prefill / chunked / 非 graph decode。
- **PagedAttention**（`forward_paged_attention` ~L841）：`torch_npu._npu_paged_attention`，仅 FULL_DECODE_ONLY decode。

这是 Ascend 特有的工程权衡：paged attention kernel 与 full graph 配合能拿到更高的 decode 计算密度，但要求 shape 进入 `pa_shape_list`。

### 9.3 GEMM 与 Cube

LLM 90%+ 的 FLOP 来自 Linear（QKV proj、O proj、MLP up/gate/down）= 一堆 GEMM。在 Ascend 上，GEMM 跑在 AI Core 的 **Cube 单元**（16×16×16 矩阵乘加阵列，§10）。decode 小 batch 时 GEMM 是瘦矩阵，Cube 利用率低；大 batch / graph 后变胖，Cube 吃满——这又回到 §2 的算术强度。

> **可扩展研究锚点**：MindIE 在 Case01 NPU 利用率（42–64%）高于 vLLM baseline（23–30%），一个待验证假设是 ATB 的 GEMM/attention kernel 更贴近 Ascend Cube 最优 tiling，或 ATB 把更多算子融合进了一张图。验证需 MindIE 与 vLLM 的 op summary 对比（H3，目前 Open）。

### 9.4 量化算子

量化是「降访存、降显存、提算术强度」的三合一武器，对 memory-bound 的 decode 尤其有效：

| 方案 | 含义 | Ascend 落点 |
|---|---|---|
| **W8A8** | 权重+激活 int8 | Case02 用 `qwen3-35b-a3b-w8a8`；vLLM-Ascend `--quantization ascend`（`platform.py` ~L134） |
| **W8A16 / W4A16** | 仅权重量化 | 降权重访存（decode 主要瓶颈） |
| **KV Cache 量化** | KV 存 int8/fp8 | 直接降 decode 访存 + 扩并发 |
| **MLA** | DeepSeek 的低秩 KV 压缩 | `AscendMLABackend`，本质也是降 KV 访存 |

量化的工程难点不在「能不能跑」，而在**精度回退**（异常值、per-channel/per-token scale）与**是否有对应高效 kernel**。这是 §17 选型时「模型支持度」的一大考量。

**本章小结**：
- vLLM 的 attention 后端可插拔，是平台适配的核心接缝；Ascend 提供标准/MLA/SFA 三类 backend。
- Ascend decode 有 FIA 与 PagedAttention 两条路径，由 graph mode 与 shape 决定。
- GEMM 跑在 Cube，利用率回到算术强度问题；量化是降访存提密度的关键武器。

---

# Part III · 芯片与驱动底层

## 10. Ascend NPU 执行模型

要解释「为什么 graph 后 stream 收敛」「为什么小 batch 喂不饱 NPU」，必须下到芯片。

### 10.1 AI Core：Cube + Vector + Scalar

Ascend 910 的计算主力是 **AI Core**（达芬奇架构），每个 core 内有三类单元：

| 单元 | 职责 | 对应算子 |
|---|---|---|
| **Cube** | 矩阵乘加（16×16×16/cycle 级阵列） | GEMM、attention 的 QK/PV |
| **Vector** | 向量运算 | RMSNorm、softmax、激活、elementwise、rope |
| **Scalar** | 标量/控制流 | 地址计算、循环控制 |

数据在 **L0/L1 buffer ↔ Unified Buffer ↔ HBM** 之间流动，由 **MTE（Memory Transfer Engine）/DMA** 搬运。一个高效 kernel 的关键是 **Cube/Vector 与 MTE overlap**——计算时同时搬下一块数据。这正是 §13.3 Overlap Analysis 的硬件依据：`Computing` 与数据搬运能否重叠，决定 NPU 是否被喂饱。

### 10.2 Stream / Task / Event：异步执行模型

NPU 是异步设备，host 通过 **Stream** 下发 **Task**，靠 **Event/Notify** 做依赖同步：

```text
Host 线程                         Device
  │ aclmdlRIExecuteAsync ───────► Stream 0: [Task][Task][Task]...
  │ (下发，不阻塞)                 Stream 2: [Task]      ↑
  │ ...                                       └ NOTIFY_WAIT（等另一 stream）
  │ StreamSynchronize ──(阻塞)──► 等 Stream 0 排空
```

- **Stream**：任务队列，同 stream 内顺序、跨 stream 可并行。
- **Task**：一个 kernel 或一次拷贝/通信。
- **Event / Notify**：跨 stream 依赖（`NOTIFY_WAIT`/`EVENT_WAIT`）。
- **SQ/CQ**（Send/Complete Queue）：host 与 device 间的硬件队列。

**这解释了 Case01 的核心现象**（§16）：

- Eager/PIECEWISE 下，一个 decode step 被拆成几十个子图 → 几十次 `aclmdlRIExecuteAsync` + 几十次 `StreamSynchronize`，用到 38 条 stream，碎片化严重。
- FULL graph replay 下，整个 step 一次 replay → `RIExecute` 326 次、stream 收敛到 2 条。**stream 变少不是并行度下降，而是执行流被收敛**（§14.5 反直觉点）。
- graph 内部同步更集中 → `NOTIFY_WAIT`/`EVENT_WAIT` 更明显，但只要 Overlap 是 `Computing` 就不是瓶颈（§14.4）。

### 10.3 从芯片看「喂饱」

`AI Core Busy = AI Core 执行计算 task 的累计时间 / profile 窗口`。它低，通常不是 kernel 慢，而是**芯片没持续收到足够大的计算任务**——回到算术强度（batch 小）或 host 喂不上（launch 碎）。这就是为什么 §16 三组配置 `25% → 31% → 50%` 的 Busy 变化能解释 TPS 变化方向。

**本章小结**：
- AI Core = Cube（矩阵）+ Vector（向量）+ Scalar；高效 = 计算与 MTE 搬运 overlap。
- NPU 异步执行靠 Stream/Task/Event；理解它才能读懂 graph 后 stream 收敛、NOTIFY_WAIT 现象。
- AI Core Busy 低 = 芯片没被喂饱，根因回到 batch 或 host 开销。

---

## 11. CANN / ACL / GE / Runtime / HCCL

NPU 之上的软件驱动栈，决定了「图怎么编、kernel 怎么launch、多卡怎么通信」。

| 层 | 角色 | CUDA 类比 | 在本文出现处 |
|---|---|---|---|
| **ACL** | Ascend Computing Language，运行时 API（device/stream/mem/model） | CUDA Runtime API | `aclmdlRIExecuteAsync` 等（§13） |
| **GE (Graph Engine)** | 图编译与执行优化 | XLA + CUDA Graph | ATB/ACLGraph 底层 |
| **Runtime** | stream/task/event/kernel 调度 | CUDA driver | §10.2 |
| **TBE / AscendC** | 算子开发与编译（kernel） | CUDA C / Triton | 自定义算子 |
| **HCCL** | 集合通信（allreduce/all-to-all/broadcast） | NCCL | §21 多卡、§19 MoE |
| **AICPU** | 在 NPU 的 CPU 侧执行的算子（常为 fallback） | — | §13 fallback 检查 |

几个对推理工程师最实用的点：

- **AICPU fallback**：某算子没有 AI Core 实现时会回退到 AICPU，慢且打断流水。msprof 里出现大量 AICPU op 是性能红旗（Case01 Q11，待采）。
- **HCCL** 是多卡推理（TP/EP/PP）的通信底座。vLLM-Ascend 通过 `PyHcclCommunicator`（`pyhccl.py` ~L37）调 `hcclAllReduce` 等，MoE 的 all-to-all 走 HCCL（§19）。
- **GE/ACLGraph** 的图优化（算子融合、内存复用）是 MindIE/ATB 高利用率的可能来源之一（待验证）。

**本章小结**：
- CANN 栈：ACL（运行时）/GE（图）/Runtime（调度）/TBE（算子）/HCCL（通信）/AICPU（fallback）。
- AICPU fallback、HCCL 通信、GE 图优化是推理工程师最该盯的三个点。

---

## 12. NV GPU 对照（便于迁移与选型）

为了选型与跨平台迁移，把 Ascend 概念映射到 NVIDIA：

| 概念 | Ascend | NVIDIA |
|---|---|---|
| 计算核 | AI Core（Cube+Vector） | SM（Tensor Core + CUDA Core） |
| 片上缓存 | L0/L1/Unified Buffer | Shared Mem / L1 / L2 |
| 显存 | HBM | HBM |
| 运行时 | CANN / ACL | CUDA Runtime |
| 图 | ACL Graph / GE | CUDA Graph |
| 通信 | HCCL | NCCL |
| 算子开发 | AscendC / TBE | CUDA / CUTLASS / Triton |
| Profiler | msprof / MindStudio | Nsight Systems/Compute |
| 推理引擎 | MindIE / vLLM-Ascend | TensorRT-LLM / vLLM |

**迁移要点**：vLLM 的调度/KV/采样逻辑跨平台通用（§4 已证），真正要重写的是 attention backend、custom op、graph wrapper、通信——也就是 vLLM-Ascend 干的事。Case04（Ascend vs NV）的核心问题正是：同模型同 workload 下，差异来自框架、算子还是芯片？这需要分层 profiling 对齐（§13）才能回答，不能凭单一数字下结论。

**本章小结**：
- Ascend↔NV 概念基本一一对应；差异主要在算子库成熟度与生态。
- 跨平台可移植的是引擎逻辑层，要重写的是硬件接缝层。

---

# Part IV · Profiling 与性能分析方法论

> 本 Part 是「Profile 分析」专家能力的核心，与 Case01 [`analysis/tech.md`](../05_cases/case01_qwen3_8b_dense/analysis/tech.md) 互为详略。

## 13. 三层执行模型与分层 Profiling

### 13.1 一个 decode step 的三层抽象

```text
┌─ Host Thread 层 ─────────────────────────────┐
│  CANN/ACL/runtime：launch、replay、sync、copy │  ← 问：Host 是否在频繁下发/等待？
├─ Ascend Hardware / Stream 层 ────────────────┤
│  Stream 上的 MatMul/Attention/MLP/Norm/Copy   │  ← 问：NPU 是否持续执行？kernel 碎不碎？
├─ Overlap Analysis 层 ────────────────────────┤
│  Computing / Communication / Free            │  ← 问：NPU 到底被喂饱没有？
└──────────────────────────────────────────────┘
```

### 13.2 分层 Profiling 流程（先业务后底层，不要一上来看 timeline）

```text
Step 1  xperf            →「快不快」：Decode TPS / TPOT / TTFT / E2E / P99
Step 2  调度/Graph 日志   →「走哪条路」：batch 分布 / PIECEWISE·FULL / replay·eager
Step 3  msprof API 统计   →「Host 开销」：RIExecute / ModelExecute / Sync / LaunchKernel 次数
Step 4  msprof op 统计    →「NPU 忙不忙」：AI Core Busy / MatMul·Attention 调用数与时长
Step 5  op_summary       →「算子慢还是空档多」：Task Duration vs Task Wait（p50/p90/p99）
Step 6  MindStudio Timeline →「空洞在哪」：stream 连续性 / Free 位置 / NOTIFY_WAIT 期间状态
```

**为什么这个顺序**：Timeline 信息密度最高、最容易被误导（§14），所以放最后；先用便宜的业务指标和日志缩小范围，再用 msprof 定位，最后用 timeline 确认。

### 13.3 三类 profiler 的边界

| 工具 | 采什么 | 适用 | 边界 |
|---|---|---|---|
| **xperf** | 业务指标 | 所有引擎 | 不解释「为什么」 |
| **msprof --application** | Host API + task + op + AI Core + timeline | vLLM 单进程 | MindIE daemon 难 attach（§15） |
| **msprof --sys-devices** | 设备级利用率趋势 | MindIE daemon | 无 kernel name / task wait / host API |
| **torch profiler** | PyTorch 算子 | vLLM / 离线 ATB | MindIE serving 路径基本不可用 |

**本章小结**：
- 一个 step 分 Host / Stream / Overlap 三层；profiling 按「业务→日志→API→op→summary→timeline」六步下钻。
- Timeline 最后看；不同 profiler 有明确边界，选错工具会得错结论。

---

## 14. 关键指标读法（最容易误读的五个）

### 14.1 AI Core Busy

`AI Core Busy Ratio ≈ AI_CORE busy time / profile 窗口`。它**不等于** `npu-smi` 实时利用率（采样窗口、口径不同），趋势一致但数值可能差。**Busy 低 ≠ 算子慢**，更多是 batch 小 / graph 没生效 / host 慢 / 供给不足 / 同步多。

### 14.2 HBM Read/Write：必须归一化

绝对带宽高**可能只是吞吐高的伴随现象**。必须换算成 `HBM/token`、`HBM/replay`、`HBM/s` 才能比较。Case01 C=8：`121746→141724` 的 HBM Read/token 反而 +15%，说明 141724 的收益不是「单 token 更省访存」（§16.3）。

### 14.3 Task Duration vs Task Wait

```text
Task Wait ≈ 当前 task.start − (上一 task.start + 上一 task.duration)
```

- **Duration** = 算子自身执行时间 → 判断「算子快不快」。
- **Wait** = 相邻 task 间空档 → 判断「task 间有没有空泡」，**不是算子执行时间，也不是排队时间**。

**陷阱**：FULL graph 后，step 间的 scheduler/sampling/replay 间隔会被归因到「下一步第一个 task 的 wait」上，导致 wait 变大但 TPS 反而升。Case01：`121746` attention wait p50 597µs（vs `113621` 27.6µs），但 duration 几乎不变、TPS 反升——**不能据此说 attention 变慢了**。

### 14.4 NOTIFY_WAIT / EVENT_WAIT

长 ≠ 坏。判据是**等待期间 Overlap 是 Computing 还是 Free**：

| 现象 | 解读 |
|---|---|
| WAIT 长 + Overlap Computing | 某 stream 在等，其他 stream 在算，通常不是瓶颈 |
| WAIT 长 + Overlap Free | 整个 NPU 在等，真空泡 |
| EVENT_WAIT 增多 + TPS 升 | graph replay 同步更集中，正常 |

### 14.5 Stream 数量

多 ≠ 好，少 ≠ 差。Case01：`113621` 38 stream（TPS 最低）vs `121746/141724` 2 stream（TPS 更高）。**stream 多往往是碎片化，少是 graph 收敛**。

### 14.6 一张「不要立刻下结论」速查表

| 现象 | 不要立刻说 | 应进一步看 |
|---|---|---|
| NOTIFY_WAIT 很长 | stream 卡住了 | 等待期 Overlap 是 Computing 还是 Free |
| stream 数减少 | 并行度下降 | AI Core Busy、TPS、replay 次数 |
| Task Wait 变大 | 算子变慢 | Task Duration、step gap、API sync |
| Host API 总耗时低 | Host 不重要 | API **count**、timeline gap、NPU Free |
| AI Core Busy 低 | 算子性能差 | batch、graph 是否生效、scheduler/sampling |
| HBM Read/s 高 | 一定更快 | 归一化到 per-token / per-replay |

**本章小结**：
- 五大易误读指标：AI Core Busy、HBM、Task Wait、NOTIFY_WAIT、stream 数——共同规律是「绝对值会骗人，要结合 Overlap、count、归一化看」。

---

## 15. MindIE Profiling 边界与替代路径

MindIE 是多进程 C++ daemon + Python worker，`msprof --application` 难以像 vLLM 那样 attach，且没有 `PIECEWISE/FULL/replay` 这种 dispatch 日志。所以分析 MindIE **不能照搬 vLLM 方法论**，要换成四层（详见 [MindIE 专题 §8](deep_dive_mindie_inference_stack_and_profiling.md)）：

| 层 | 手段 | 回答 | 是否需 msprof |
|---|---|---|---|
| 1 | xperf | 快不快 | 否 |
| 2 | 内置 benchmark（`MINDIE_LLM_BENCHMARK_ENABLE=1`）+ API `batch_size`/`queue_wait_time` | batch 与 queue 各占多少 | 否 |
| 3 | scheduler/engine 日志（`Schedule-scheduling` / `Request-Response`） | scheduler 看到了什么 | 否 |
| 4 | 进程级 msprof（attach python worker）/ ATB 离线 profiling | NPU 忙不忙 / kernel 上限 | 是 |

**严谨表述模板**（供报告引用）：

> MindIE 侧由于 daemon profile 限制，目前只能做 xperf + 设备级利用率对照，**不能做 kernel-level 强归因**，除非获得 application-level profile 或 ATB/MindIE 内部 profiling。

这条边界是专业性的体现：**没有证据时只提假设，并写明需要什么证据才能闭合**。

**本章小结**：
- MindIE 多进程黑盒，profiling 走「xperf → 内置 benchmark/API → scheduler 日志 → 进程级 msprof」四层。
- 缺 application profile 时，只能做设备级对照，禁止 kernel 级强归因。

---

# Part V · Case 实战：证据闭环

## 16. Case01 复盘：Qwen3-8B / 910B4 / TP=1

四组配置（workload `i20-o10`）：

| test_id | 引擎 | 关键配置 |
|---|---|---|
| `112524` | MindIE | `maxBatchSize=4` |
| `113621` | vLLM-Ascend | 无 graph，`max-num-seqs=8` |
| `121746` | vLLM-Ascend | 13 桶 + `FULL_DECODE_ONLY`，`max-num-seqs=8` |
| `141724` | vLLM-Ascend | 同上 graph，`max-num-seqs=128` |

### 16.1 Q03：FULL_DECODE_ONLY 为什么 +14%（强闭合）

C=8 下 `113621 → 121746`，Decode TPS 86.78 → 99.25（+14%）。**三层证据闭合**：

| 层 | 证据 |
|---|---|
| 业务 (xperf) | Decode TPS +14% |
| 日志 | decode batch 分布**几乎相同**（96 步 batch=8）；dispatch 从 `PIECEWISE×117` → `FULL×220` |
| msprof | `RIExecute` 9611→326（−96.6%）、`ModelExecute`/`StreamSync` 同步骤降、stream 38→2、AI Core Busy 25%→31% |

**因果链**：

```text
FULL_DECODE_ONLY
  → decode 从 PIECEWISE 子图碎片 execute 收敛为 FULL graph replay
  → Host execute/sync 次数 −96%
  → NPU stream 执行规整（38→2）
  → AI Core Busy ↑（计算密度提升）
  → Decode TPS ↑14%
```

**关键判断**：收益**不是** batch 变大（batch 分布相同），而是执行路径收敛降低 host 固定开销（§2.3）+ 算子路径切到 paged attention（§7）。这与第一性原理完全自洽。

### 16.2 Q07 主路径：max-num-seqs 8→128（C≥16 闭合）

`max-num-seqs` 是 decode active sequence 上限（§5.1）。C=8 时它不起作用（batch 本就 ≤8）；C≥16 时：

- `max-num-seqs=8` 把 decode batch 死锁在 8，永远命中不了 16/32/.../128 的 graph 桶。
- `max-num-seqs=128` 让 batch 涨到 16/32/64/128，命中更大桶。证据：C=16 时 `141724` 有 47 步 batch=16，`121746` 顶在 8。

**因果链**（C≥16）：

```text
max-num-seqs 8→128
  → 更大 decode batch
  → 命中更大 graph bucket
  → 单步算术强度↑（§2.2）
  → AI Core Busy↑ / Decode TPS 非线性↑
```

高并发收益巨大：C=100 时 `141724` Decode TPS 806.8 vs `113621` 89——一个数量级差距。

### 16.3 Q07 副路径：C=8 下 121746→141724（现象证实，根因未闭合）

反直觉现象：C=8 时两者 scheduler batch 都是 8、都走 FULL graph，但 TPS 99.25→145.33（+46%），AI Core Busy 31%→50%。

**已知（msprof 归一化）**：

| 指标 | 121746 | 141724 | 解读 |
|---|---|---|---|
| replay/s | 10.8 | 20.5（+89%） | **replay 更密**（强支持） |
| replay 间隔 | 92.5ms | 48.8ms | step 间 gap 减半 |
| AI_CORE/token | 3.31ms | 3.58ms（+8%） | per-token 设备成本**没降** |
| HBM Read/token | — | +15% | 不是更省访存 |
| Attention dur p50 | 33.7µs | 21.3µs | 单 kernel 略快 |
| EventSync/token | — | +6.4× | sync 绝对量更高（被更高 replay 频率覆盖） |

**严谨结论**：最强证据指向「**replay 更密 + 单次 replay 略快**」的组合，而**不是**「单 token 设备成本大降」。但「为什么 `max-num-seqs=128` 在相同 batch=8 下导致 runtime replay 节奏不同」**尚未闭合**——可能与 graph capture/workspace 布局、TaskUpdate（11.7k→22.4k）、async 调度队列状态、profile 窗口 steady-state 占比有关。需补：稳态窗口对齐、dispatch 日志、workspace dump。

> **这是专家素养的示范**：现象用 msprof 实锤，但拒绝把未验证的机制写成「根因」。对外表述固定为「现象已证实，根因未完全闭合」。

### 16.4 Q05/Q06：MindIE 平台化与 TPOT（已证实）

MindIE C≥8 后 Decode TPS 平台化在 ~125 tokens/s，TPOT 随并发线性恶化。**已用内置 benchmark + mstx trace 闭合**：

| 假设 | 状态 | 证据 |
|---|---|---|
| H5a：`maxBatchSize=4` → 每步 batch=4 → 系统 TPS ≈ 4/T_step | **证实** | API + mstx：batch=4 占 92–99%；step ~36ms → TPS ~111 |
| H6a：TPOT ≈ queue wait ≈ (C/4)×T_step；compute flat | **证实** | mstx gap 72/143/433ms（C=8/16/50）；forward 27.7ms flat |
| H6b：TTFT 升来自 prefill 排队 | 部分闭合 | prefill forward ~36ms flat，TTFT 代理 117→971ms |

**结论**：MindIE 平台化是 `maxBatchSize=4` 的 scheduler 硬上限造成的，**不是 kernel 变慢**；TPOT 恶化是排队（queue wait）摊入，不是 decode step 变慢。这与 vLLM `141724` 的高吞吐**机制完全不同，不可混谈**——MindIE 没有等价的 `max-num-seqs=128` 旋钮。

### 16.5 四组配置总表（C=8）

| 配置 | Decode TPS | TPOT | AI Core Busy | stream | RIExecute |
|---|---:|---:|---:|---:|---:|
| `113621` vLLM baseline | 86.78 | 64.1ms | 25% | 38 | 9611 |
| `121746` +graph | 99.25 | 57.6ms | 31% | 2 | 326 |
| `141724` +max-num-seqs=128 | 145.33 | 36.7ms | 50% | 2 | 624 |
| `112524` MindIE | 126.89 | 78.7ms | 42–64%（手记） | — | — |

**本章小结**：
- Q03（graph +14%）与 Q07 主路径（max-num-seqs C≥16）已三层证据强闭合。
- Q07 副路径（C=8）现象证实、根因开放，示范「不强行闭合」。
- MindIE 平台化（Q05/Q06）由 `maxBatchSize=4` + 排队解释，与 vLLM 机制不可混谈。

---

# Part VI · 选型

## 17. 推理引擎选型决策框架

**没有银弹**。选型 = 在你的约束下做多维权衡。下面给一个可执行框架。

### 17.1 四个维度

```text
                      ┌─ 性能：你的 workload 下谁更快（必须自测，别信通用 benchmark）
   选型 = f(          ├─ 机制：调度/KV/graph 旋钮是否覆盖你的场景
                      ├─ 工程：部署/运维/可观测/稳定性/团队熟悉度
                      └─ 生态：模型支持/量化/多模态/社区/更新速度  )
```

### 17.2 性能维度：必须自测，且分 workload

Case01 已证明结论高度依赖 workload 与配置：

- **短输入短输出 + 中低并发**（如 `i20-o10`, C≤8）：Case01 中 **MindIE 全面领先**（Decode 126.9 vs vLLM baseline 86.8），prefill 优势更大（C=1 prefill 2.4×）。
- **高并发吞吐优先**：调优后的 **vLLM-Ascend（FULL_DECODE_ONLY + 大 max-num-seqs）可远超 MindIE**（C=100 Decode 806 vs 124），因为它能开大 decode batch，而 Case01 MindIE 卡在 `maxBatchSize=4`。
- **延迟敏感（低并发首 token）**：MindIE TTFT 显著更低（C=1 0.058s vs 0.16s）。

> **铁律**：任何「A 比 B 快 X%」都必须绑定 (模型, workload, 并发, 配置, 版本)。脱离这五元组的性能结论无意义。

### 17.3 机制维度：旋钮是否够用

| 你的需求 | 看 vLLM-Ascend | 看 MindIE |
|---|---|---|
| 高并发开大 batch | `max-num-seqs` 可调到很大 | 受 `maxBatchSize` 语义约束（需确认上限策略） |
| 细粒度 graph 控制 | `CUDAGraphMode` + capture sizes 用户可控 | ATB 内建，用户可控度低 |
| prefix caching / chunked prefill | 原生支持 | 需查 MindIE 对应能力 |
| PD 分离 | 原生 + 2MiB 对齐 KV（§6.4、§21） | 华为有 PD 方案 |
| 可观测/二次开发 | 开源、可插桩 | 闭源为主，靠内置 benchmark/MSTX |

### 17.4 工程与生态维度

| 维度 | vLLM-Ascend | MindIE |
|---|---|---|
| 开源/可改 | ✅ 开源 | ❌ 闭源为主 |
| 与 NV/vLLM 生态一致 | ✅（同一套 API/概念） | ❌ 自成体系 |
| 华为官方支持/SLA | 社区 + 华为参与 | ✅ 官方 |
| 新模型跟进 | 跟 vLLM 上游快 | 看华为节奏 |
| 开箱即用 + 调优默认 | 需调（如 graph/max-num-seqs） | 默认较优（高利用率） |
| profiling 友好度 | ✅（application msprof） | ⚠️（daemon 受限，§15） |

### 17.5 决策树

```text
是否强约束华为官方支持 / 已有 MindIE 部署？
├─ 是 → MindIE 为主，用本文方法论调 maxBatchSize / queue delay
└─ 否
   ├─ 需要与现有 vLLM/NV 生态统一、要二次开发、要高并发吞吐？
   │   → vLLM-Ascend（务必开 FULL_DECODE_ONLY + 合理 max-num-seqs）
   └─ 低并发极致延迟、短请求为主、要开箱高利用率？
       → MindIE 往往更省心（Case01 佐证）
最终：在你的真实 workload 上各跑一遍 xperf + 分层 profile 再拍板。
```

**本章小结**：
- 选型 = 性能 × 机制 × 工程 × 生态的多维权衡，没有银弹。
- 性能结论必须绑定 (模型, workload, 并发, 配置, 版本) 五元组并自测。
- 经验法则：高并发吞吐/二次开发/生态统一 → vLLM-Ascend；官方支持/低并发延迟/开箱即用 → MindIE。

---

# Part VII · 扩展研究方向（可继续深入的锚点）

> 本 Part 每节都是一个「可独立成篇」的研究入口，给出原理要点 + 本仓库源码/Case 锚点 + 待验证问题，便于后续深挖。

## 18. 总览：六个纵深方向

```text
本文（Dense 主干）
   ├─ §19 MoE：稀疏专家、expert 并行、all-to-all  ── Case02
   ├─ §20 多模态 VLM：vision encoder、visual token ── Case03
   ├─ §21 并行与分布式：TP/EP/PP/DP、PD 分离、HCCL
   ├─ §22 量化与压缩：W8A8/KV量化/MLA
   ├─ §23 投机解码：draft-verify、rejection sampling
   └─ §24 前沿：长上下文、PD 解耦调度、KV 卸载
```

## 19. MoE（对应 Case02）

**原理**：MoE 把 FFN 换成 N 个专家 + router，每 token 只激活 top-k 个专家（如 Qwen3-A3B）。省 FLOP，但带来三个推理难题：

1. **低并发效率塌陷**：token 少时，每个专家分到的 token 极少，expert GEMM 变成一堆瘦小矩阵，Cube 利用率极低（回到 §2 算术强度）。这是 Case02 的核心问题（Q13：为何 A3B 低并发比 8B 还差）。
2. **all-to-all 通信**：EP（专家并行）下 token 要 dispatch 到不同卡的专家再 combine，走 HCCL all-to-all，难被计算掩盖（Q15）。
3. **动态 shape**：每个专家 token 数动态，graph capture 更难（Q14）。

**本仓库源码锚点**：

- `AscendFusedMoE`（`fused_moe/fused_moe.py` ~L287）、共享专家 `AscendSharedFusedMoE`（~L569）。
- 通信：`setup_moe_comm_method`（`moe_comm_method.py` ~L55）提供 `AlltoAllCommImpl`/`MC2CommImpl`；`TokenDispatcherWithAll2AllV` 走 HCCL；融合 kernel `dispatch_gmm_combine_decode`（`csrc/`）。
- 负载均衡：`EPLBUpdator`（`eplb/eplb_updator.py`）——专家热度不均时动态重排。

**待研究**：MC2（融合通信）vs 朴素 all-to-all 的收益；EPLB 对尾延迟影响；MoE 下 `FULL_DECODE_ONLY` 可行性。

## 20. 多模态 VLM（对应 Case03）

**原理**：VLM = vision encoder（ViT）+ projector + LLM。图片经 encoder 变成一串 **visual token** 拼到文本 token 前做 prefill。

**推理影响**：

- visual token 数量大（一张高清图可能数百~数千 token）→ **prefill 变重、TTFT 显著上升**（Q16）。
- encoder 与 LLM 是异构计算，调度上可流水（encoder 算下一张图时 LLM decode 上一个请求）。
- 多图/视频场景 KV 占用暴涨。

**锚点**：本仓库 `04_operators/vlm_ops.md`、Case03 规划。vLLM v1 的 `SchedulerOutput` 已含 encoder 元数据（§4.1），是 VLM 调度的接缝。

**待研究**：visual token 压缩/裁剪对精度-性能曲线；encoder 与 decode 的 overlap 调度；多模态 prefix caching。

## 21. 并行与分布式 + PD 分离

**并行维度**：

| 并行 | 切什么 | 通信 | 适用 |
|---|---|---|---|
| TP（张量并行） | 权重按 head/hidden 切 | allreduce（每层） | 单机多卡降显存、提算力 |
| EP（专家并行） | 专家分到不同卡 | all-to-all | MoE |
| PP（流水并行） | 层分到不同卡 | P2P | 超大模型跨节点 |
| DP（数据并行） | 请求分到不同副本 | 无（独立） | 提吞吐 |

**PD 分离（Prefill/Decode Disaggregation）**：把 compute-bound 的 prefill 和 memory-bound 的 decode 放到**不同卡/池**，各自用最优配置，再通过 KV 传输衔接。这就是 §6.4 里 vLLM-Ascend 对 KV 做 **2 MiB 对齐**（`_align_memory`）的原因——为跨节点 KV 搬运服务。

**锚点**：`init_ascend_model_parallel`（`parallel_state.py` ~L30）建各种进程组（MC2/MLP-TP/EPLB）；`PyHcclCommunicator` 通信底座。

**待研究**：PD 分离的 KV 传输带宽 vs 收益；TP 通信在 Ascend 上能否被 `matmul_allreduce_add_rmsnorm` 融合掩盖。

## 22. 量化与压缩

承接 §9.4。研究方向：W8A8 精度回退控制、KV cache fp8、MLA 低秩 KV、激活异常值处理（如 per-token scale）。Case02 已用 `w8a8`。**待研究**：Ascend 上各量化方案的 kernel 成熟度与实测加速比。

## 23. 投机解码（Speculative Decoding）

**原理**：用小 draft 模型一次猜 k 个 token，大模型一次 verify，接受则跳步——把 memory-bound 的 decode 变成更 compute-bound 的批量 verify，提升单请求 token 速度。

**锚点**：vLLM v1 已内建 `RejectionSampler`（`sample/rejection_sampler.py` ~L30），`SchedulerOutput` 含 spec-decode 元数据，`schedule()` 支持 `num_tokens_with_spec`。**待研究**：Ascend 上 draft+verify 的 graph 配合、接受率与吞吐的权衡。

## 24. 前沿

- **长上下文**：KV 随长度爆炸 → KV 量化/卸载（offload 到 host/SSD）、稀疏/线性 attention、prefix caching。
- **解耦调度**：把 prefill/decode 当独立可调度资源（PD 分离 + 全局调度器）。
- **稀疏 attention（SFA）**：本仓库已有 `AscendSFABackend`，DeepSeek 风格稀疏 MLA 的工程化。

**本章小结**：
- 六大纵深：MoE、VLM、并行/PD 分离、量化、投机解码、长上下文，各有源码/Case 锚点。
- 共同主线仍是本文的第一性原理：算术强度、访存、固定开销、通信掩盖。

---

# Part VIII · 成为 Engine 专家

## 25. 知识地图、学习路径与速查

### 25.1 六类专家能力（自检表）

| 能力 | 达标标志 | 本文对应 |
|---|---|---|
| 现象解释 | 看到数据能从 scheduler/graph/kernel/chip 多层归因 | §1–§3、§16 |
| Profile 分析 | 能从 timeline/op summary/HCCL trace 定位瓶颈 | §13–§15 |
| 框架机制 | 能讲清调度/KV/graph/decode loop | §4–§8 |
| 算子理解 | 能解释 attention/GEMM/MoE 为何快慢 | §9 |
| 芯片理解 | 能用 NPU 执行模型解释性能现象 | §10–§12 |
| 优化闭环 | 假设→实验→证据→验证→沉淀规则 | §16、Case01 |

### 25.2 推荐学习路径（按问题深度，非时间）

```text
L1 看懂数据    → §1 指标 + §16 现象
L2 懂框架机制  → §4–§8 源码逐层
L3 读懂 Profile → §13–§14 + Case01 tech.md
L4 做根因分析  → §16 + hypothesis.md（学会建假设树、标证据状态）
L5 做系统优化  → §17 + 07_optimization/
L6 扩展纵深    → §19–§24（MoE/VLM/并行/量化/投机）
```

### 25.3 优化决策速查（看到性能问题按层定位）

```text
Workload  → input/output/并发定义是否合理？
   ↓
Scheduler → batch 形成是否合理？max-num-seqs/maxBatchSize 是否卡住？
   ↓
Graph     → 是否命中 FULL replay？fallback 多不多？
   ↓
Memory/KV → KV/HBM/block 是否瓶颈？是否 memory-bound？
   ↓
Kernel    → attention/GEMM/norm 是否慢？是否 AICPU fallback？
   ↓
Chip      → AI Core Busy / Cube 利用率 / HCCL 是否阻塞？
```

### 25.4 「Decode TPS 低」排查清单

1. batch 分布（日志）→ 2. `max-num-seqs`/`maxBatchSize` → 3. graph dispatch（FULL?）→ 4. AI Core Busy → 5. Overlap Free → 6. Host API count → 7. sampling/scheduler 耗时 → 8. KV/HBM。

### 25.5 专家心法（贯穿全文的元规则）

1. **先归类再下钻**：compute / memory / overhead bound？
2. **绝对值会骗人**：Task Wait、HBM/s、stream 数都要结合上下文/归一化。
3. **没有证据只提假设**：写明需要什么证据才能闭合（学 hypothesis.md）。
4. **结论绑定五元组**：模型/workload/并发/配置/版本。
5. **机制 > 调参**：知道为什么，才能迁移到下一个问题。

---

## 附录 A · 全文核心数据表（Case01, C=8）

| 配置 | Decode TPS | TPOT(ms) | AI Core Busy | Stream | RIExecute | ModelExecute |
|---|---:|---:|---:|---:|---:|---:|
| `113621` baseline | 86.78 | 64.1 | 25% | 38 | 9611 | 9754 |
| `121746` +graph | 99.25 | 57.6 | 31% | 2 | 326 | 333 |
| `141724` +seqs128 | 145.33 | 36.7 | 50% | 2 | 624 | 630 |
| `112524` MindIE | 126.89 | 78.7 | 42–64% | — | — | — |

## 附录 B · 关键源码索引（详见 `source_index_for_article.md`）

| 主题 | vLLM | vLLM-Ascend | MindIE |
|---|---|---|---|
| 调度 | `v1/core/sched/scheduler.py::Scheduler.schedule` | 复用 vLLM | `src/scheduler/scheduler.cpp::Scheduler::Schedule` |
| KV | `v1/core/kv_cache_manager.py` + `block_pool.py` | `model_runner_v1.py::initialize_kv_cache_tensors` | `BlockSpaceManager` + `KVCachePool` |
| Graph | `compilation/cuda_graph.py::CUDAGraphWrapper` | `compilation/acl_graph.py::ACLGraphWrapper` | ATB 内建 |
| Runner | `v1/worker/gpu_model_runner.py` | `worker/model_runner_v1.py::NPUModelRunner` | `mindie_llm/text_generator/generator.py` |
| Attention | `v1/attention/backend.py` | `attention/attention_v1.py::AscendAttentionBackend` | `atb_llm` ATB ops |
| 采样 | `v1/sample/sampler.py::Sampler` | 复用 vLLM | PluginManager sample |

## 附录 C · 术语速查

PagedAttention（KV 分页管理）· FULL_DECODE_ONLY（仅 decode 用 full graph）· capture/replay（录制/回放图）· FIA（`npu_fused_infer_attention_score`）· PA（`_npu_paged_attention`）· AI Core Busy（NPU 计算占比）· Task Wait（相邻 task 空档）· Overlap（Computing/Communication/Free）· HCCL（集合通信）· EP（专家并行）· PD 分离（prefill/decode 解耦）· MC2（Ascend 融合通信）· EPLB（专家负载均衡）· MLA（DeepSeek 低秩 KV）。完整表见 [`CONTEXT.md`](../CONTEXT.md) §十。

## 附录 D · 相关文档

| 文档 | 用途 |
|---|---|
| [`deep_dive_mindie_inference_stack_and_profiling.md`](deep_dive_mindie_inference_stack_and_profiling.md) | MindIE 专题（生命周期/scheduler/profiling 边界） |
| [`source_index_for_article.md`](source_index_for_article.md) | 全栈源码索引（vLLM/vLLM-Ascend/MindIE） |
| [`../05_cases/case01_qwen3_8b_dense/analysis/tech.md`](../05_cases/case01_qwen3_8b_dense/analysis/tech.md) | Case01 profiling 实战 |
| [`../05_cases/case01_qwen3_8b_dense/analysis/hypothesis.md`](../05_cases/case01_qwen3_8b_dense/analysis/hypothesis.md) | Case01 假设树 |
| [`../CONTEXT.md`](../CONTEXT.md) | 仓库总纲与术语表 |

---

*文档版本：2026-06-07 · 基于 `src/vllm`(~0.18) / `src/vllm-ascend`(0.18.0rc1) / `src/MindIE-LLM` 当前可见源码 · Case01 xperf `112524/113621/121746/141724` · 凡标「待验证/未闭合」处均需进一步证据。*
