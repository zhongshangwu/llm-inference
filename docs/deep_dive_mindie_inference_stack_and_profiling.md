# MindIE 推理栈原理与性能分析指南：从 Scheduler 到 ATB Models

> 基于 `src/MindIE-LLM` 源码、Case01 xperf 数据与 Ascend Profiling 边界的 LLM Serving 技术深潜  
> **Case01 关联**：[`05_cases/case01_qwen3_8b_dense/`](../05_cases/case01_qwen3_8b_dense/) · Exp05 Q05/Q06  
> **源码索引**：[`source_index_for_article.md`](source_index_for_article.md)

---

## 0. 摘要

Case01 在 Qwen3-8B / Atlas 800I A2 / TP=1 场景下对比了 MindIE（test_id `112524`）与三组 Ascend vLLM 配置。vLLM 侧已通过 scheduler 日志、`CASE01_PROFILE` 与 `msprof --application` 闭合了 graph replay 与 `max-num-seqs` 的因果链；MindIE 侧则遇到不同问题：

1. **系统 Decode TPS 在 C≥8 后平台化于 ~125 tokens/s**，几乎不随并发扩展（Q05）；
2. **单请求 TPOT / E2E 随并发急剧恶化**，但 TTFT 在高并发下仍继续上升（Q06）；
3. **`msprof --application` 无法像 vLLM 一样 attach 到 MindIE daemon**，缺少 application-level timeline。

本文首先建立 MindIE 在 Ascend 软件栈中的位置，然后沿 **HTTP → C++ Scheduler → Python Generator → ATBModelWrapper → atb_llm → ATB → CANN** 逐层梳理一次 decode step 的源码路径；接着用 Case01 数据解释平台化与 TPOT 恶化的 **机制假设**（`maxBatchSize=4` decode budget、queue wait 摊入 TPOT）；最后给出 **不依赖 msprof application** 的可执行 profiling 方案：内置 benchmark API、`benchmark.jsonl`、scheduler 日志、`MIES_PROFILER_MODE`、进程级 msprof 与 ATB 离线 profiling。

**关键边界**：H5a/H6a 目前为 **源码机制 + xperf 现象** 支持的假设，尚未用 runtime batch 日志或 benchmark 回传完成闭合。文中凡未实测处均标注「待验证」。

---

## 1. 为什么 MindIE 性能分析不能照搬 vLLM 方法论

### 1.1 两个引擎面对的不是同一个 observability 模型

Ascend vLLM（Case01 `113621` / `121746` / `141724`）的执行路径相对集中：

```text
sglang-router → vLLM EngineCore (Python)
  → Scheduler.schedule()
  → NPUModelRunner.execute_model()
  → ACLGraph capture/replay（可选）
  → torch_npu / CANN
```

vLLM 侧可在同一 Python 进程内同时获得：

- scheduler 输出的 `num_scheduled_reqs`；
- `compilation-config` 决定的 graph mode（PIECEWISE / FULL）；
- `msprof --application` 下的 `ModelExecute` / `StreamSynchronize` 计数。

MindIE 则是 **多进程、多语言** 栈：

```text
mindieservice_daemon (C++)
  → LlmEngine / Scheduler (C++)
  → Python worker: Generator / PluginManager
  → ATBModelWrapper → atb_llm ModelRunner
  → ATB graph execute (C++/CANN)
  → Ascend NPU
```

**结论**：MindIE 的瓶颈可能在 C++ scheduler queue、Python 胶水层、ATB kernel 或 NPU 任一环节；仅采 `msprof --application` 且 attach 错进程，会得出不完整甚至误导性结论。

**源码证据**：

- C++ server 与 Python executor 分离：`src/MindIE-LLM/src/server/daemon/llm_daemon.cpp` 启动服务；模型执行在 `mindie_llm/text_generator/generator.py`。
- Application profiler 走 `ms_service_profiler`，非 msprof API：`mindie_llm/utils/prof/profiler.py` 导入 `ms_service_profiler.Profiler`。
- 编译期 `WITH_PROF` 才启用 C++ span：`src/MindIE-LLM/src/server/endpoint/endpoint_def.h` 中 `#ifdef WITH_PROF` 否则 `#define PROF(...) 0`。

**解释**：Case01 对 vLLM 有效的「log → profile 计数对齐」模板，在 MindIE 上必须拆成 **服务级 trace（MSTX）** + **内置 benchmark** + **scheduler 日志** + **device 级 msprof** 四层。

---

### 1.2 Case01 已观测到的 MindIE 性能指纹

数据来自 `05_cases/case01_qwen3_8b_dense/results/mindie.csv`（xperf `112524`，workload i20-o10）：

| C | Decode TPS | TPOT (ms) | TTFT (ms) | E2E (s) |
|---:|---:|---:|---:|---:|
| 4 | 120.83 | 30.2 | 57 | 0.33 |
| 8 | 126.89 | 60.8 | 74 | 0.62 |
| 16 | 127.01 | 126.2 | 81 | 1.22 |
| 50 | 125.36 | 388.4 | 356 | 3.85 |
| 100 | 123.85 | 394.3 | 2342 | 5.89 |

**结论**：

1. C≥8 时 Decode TPS 极差/均值 < 11% → **系统吞吐平台化**（Q05）；
2. C=4→8 时 TPOT ≈ 2×，与并发翻倍同量级 → 像 **固定每步产出下 queue 等待摊入 TPOT**（Q06 初步信号）；
3. C≥50 时 TPOT ~390ms 平台，但 TTFT 继续升至 2.3s → **prefill 排队** 与 decode queue 需分开建模。

与 vLLM `141724` 对比（同 C）：

| C | MindIE Decode | 141724 Decode | MindIE E2E | 141724 E2E |
|---:|---:|---:|---:|---:|
| 8 | 126.9 | 145.3 | 0.62s | 0.53s |
| 100 | 123.9 | 806.8 | 5.89s | 1.16s |

MindIE 呈现 **低系统吞吐上限 + 高并发单请求体验差**；vLLM 141724 则 **高吞吐 + 高并发 E2E 仍可控**。解释 Q05/Q06 **不能引用 vLLM 的 graph bucket / max-num-seqs 机制**。

---

## 2. Ascend LLM 软件栈：MindIE、atb-models、ATB 与 CANN

### 2.1 分层定义

| 组件 | 定位 | 仓库中的落点 | 类比（vLLM 侧） |
|---|---|---|---|
| **MindIE Service** | HTTP/gRPC 服务、请求路由、C++ Scheduler | `src/MindIE-LLM/src/server/`、`src/scheduler/` | vLLM API server + Engine |
| **MindIE LLM (Python)** | Generator、Plugin、Sampling、KV 池 | `src/MindIE-LLM/mindie_llm/` | vLLM `LLMEngine` / model runner |
| **atb-models (atb_llm)** | 具体模型结构 → ATB 图 | `src/MindIE-LLM/examples/atb_models/atb_llm/` | vLLM model implementation |
| **ATB** | Transformer 高性能算子/图库 | `ATB_SPEED_HOME_PATH`，动态库 | fused kernels / custom ops |
| **CANN / ACL** | Runtime、stream、kernel launch | Ascend 安装栈 | CUDA / cuDNN |

推荐栈图：

```text
用户请求 / OpenAI API
        ↓
MindIE Service (C++ Endpoint + Daemon)
        ↓
Scheduler / KV Block Manager / Sampling 调度
        ↓
Python Generator + PluginManager
        ↓
ATBModelWrapper → atb_llm ModelRunner
        ↓
ATB Attention / MLP / RMSNorm / PagedAttention 图
        ↓
CANN ACL / Runtime
        ↓
Ascend NPU (AI Core / HBM)
```

### 2.2 源码如何证明 MindIE 使用 atb-models

`ATBModelWrapper` 直接构造 `atb_llm.runner.ModelRunner`：

```python
# mindie_llm/modeling/model_wrapper/atb/atb_model_wrapper.py
from atb_llm.runner.model_runner import ModelRunner

self.model_runner = ModelRunner(
    model_name_or_path=model_id,
    rank=rank,
    local_rank=local_rank,
    npu_id=npu_device_id,
    world_size=world_size,
    ...
)
```

Case01 部署配置（`05_cases/case01_qwen3_8b_dense/env.md`）中 `backendType: atb`，与上述代码路径一致。

**结论**：MindIE 运行 Qwen3-8B 时，模型 forward **不是** 纯 PyTorch eager，而是 **atb_llm 组织的 ATB 执行图**。

### 2.3 与 vLLM-Ascend 栈的对比

```text
vLLM-Ascend:
  vLLM Scheduler → NPUModelRunner → torch_npu + ACLGraph → CANN

MindIE:
  C++ Scheduler → PluginManager → ATBModelWrapper → ATB graph → CANN
```

| 能力 | vLLM-Ascend | MindIE + ATB |
|---|---|---|
| Continuous batching | vLLM `Scheduler` | C++ `Scheduler::Schedule` + FCFS policy |
| Paged KV | vLLM block manager | `BlockSpaceManager`（C++）+ `KVCachePool`（Python） |
| Graph 加速 | `cudagraph_mode=FULL_DECODE_ONLY` | ATB 预构建 graph + `execute_ascend_operator`（非 vLLM 同名 API） |
| Decode batch 上限 | `max-num-seqs` | `maxBatchSize`（ScheduleConfig） |
| Application profile | `msprof --application` + vLLM 单进程 | `ms_service_profiler` + 内置 benchmark；msprof application 受限 |

---

## 3. 一次 Decode Step 的完整生命周期（源码路径）

以下描述 **单个 decode token step**（`ForwardMode::DECODE`），从请求已在 running 队列开始。

### 3.1 阶段总览

```text
[1] C++ Scheduler::Schedule()
      → 选出本轮 decode batch（≤ maxBatchSize）
      → 记录 queueWaitTime
[2] Engine 下发 model batch 到 Python executor
[3] Generator.generate_token()
      → PluginManager: preprocess → forward → sample → postprocess
[4] GeneratorTorch.forward()
      → ATBModelWrapper.forward_tensor()
[5] atb_llm: prepareInputs → operatorExecute (ATB graph)
[6] CANN launch on NPU
[7] sample → token 返回 C++ Endpoint → stream 给客户端
```

### 3.2 [1] Scheduler：decode batch budget

`Scheduler::Schedule` 根据 PD 优先级决定本轮 batch 上限：

```cpp
// src/scheduler/scheduler.cpp
size_t batchSize = (pdPriorityType == PDPriorityType::PREFILL_FIRST)
    ? schedulerConfig_->maxPrefillBatchSize
    : schedulerConfig_->maxBatchSize;
SchedulingBudget budget(budgetTokenNum, batchSize, schedulerConfig_);
```

**结论**：decode 轮次的 **最大并发 sequence 数** 由 `maxBatchSize` 封顶，与 vLLM 的 `max-num-seqs` 角色类似。

Case01 MindIE 部署：`maxBatchSize=4`（`env.md`）。若每步 decode 实际调度 4 seq、每 seq 产出 1 token，则 **系统 Decode TPS 上限 ≈ 4 / t_step**。若 `t_step ≈ 32ms`，则理论上限 ≈ 125 tokens/s——与观测 ~127 tokens/s **数量级吻合**（H5a 待日志确认）。

**运行时证据（待采集）**：grep `[Scheduler|Schedule-scheduling]` 中的 `batch size:` 字段。

### 3.3 [1b] Queue wait 的定义

在调度前，`LlmEngine::RecordEngineMetrics` 为每个 seq 计算 queue wait：

```cpp
// src/engine/llm_engine.cpp
auto waitTime = duration_cast<MicroSeconds>(now - seqGroup->arriveTime);
if (seqGroup->metrics_.responseTime_ != INVALID_TIME) {
    // 上次 decode 或 prefill 结束 → 本轮重新被调度的间隔
    waitTime = duration_cast<MicroSeconds>(now - seqGroup->metrics_.responseTime_);
}
seqGroup->metrics_.queueWaitTime_ = static_cast<uint64_t>(waitTime.count());
```

**结论**：MindIE 源码中的 `queueWaitTime` **不是** HTTP 排队时间 alone，而是 **上一 token 完成到本轮被 scheduler 再次选中** 的间隔（微秒）。高并发下该值增大，会直接摊入客户端观测的 TPOT（Q6a 机制基础）。

### 3.4 [2–3] Python Generator 流水线

`PluginManager.generate_token` 是 decode step 的核心 orchestrator：

```python
# mindie_llm/text_generator/plugins/plugin_manager.py
@timer.track_time_async("generate_token")
def generate_token(self, input_metadata, warmup=False):
    prof = span_start("preprocess")
    ...
    prof = span_start("forward", True)   # sync=True → npu.current_stream().synchronize()
    result = self.generator_backend.forward(...)
    span_end(prof, True)
    prof = span_start("sample")
    sampling_output = self.generator_backend.sample(...)
    prof = span_start("postprocess")
```

**结论**：

- `forward` span 含 **NPU synchronize**，适合度量 **纯 compute**；
- `generate_token` 含 preprocess/sample/postprocess，接近 **单步 wall time**；
- `@timer.track_time` 在 `MINDIE_LLM_BENCHMARK_ENABLE=1` 时写入 `benchmark.jsonl`。

### 3.5 [4–5] ATB 模型执行

`GeneratorTorch.forward` 调用 `ATBModelWrapper.forward_tensor`，最终进入 atb_llm 的 `execute_ascend_operator`。以 DeepSeek 模型为例（Qwen 系结构类似），forward 内部分为：

```python
# examples/atb_models/atb_llm/models/deepseekv2/flash_causal_deepseekv2.py
prof = span_start("prepareInputs", True)
acl_inputs, acl_param, perf_start_time = self.prepare_inputs_for_ascend(...)
span_end(prof, True)

prof = span_start("operatorExecute", True)
logits = self.execute_ascend_operator(acl_inputs, acl_param, is_prefill, ...)
span_end(prof, True)
```

**结论**：ATB 路径的可观测粒度至少分为 **Host 侧 prepare** 与 **NPU graph execute** 两段；`MIES_PROFILER_MODE=1` 时可通过 `ms_service_profiler` 采集。

### 3.6 [7] 响应 metrics 回传

每个 decode step 完成后：

```cpp
// src/engine/model_exec_output_handler.cpp
response->metrics.batchSize = responsesToCallback.size();
response->metrics.queueWaitTime = queueWaitTimes.at(i);
```

若开启 benchmark，OpenAI 响应中会附加：

```cpp
// single_req_vllm_openai_infer_interface.cpp
InsertPerfInfoIntoJson(..., {"batch_size", "queue_wait_time"});
tmpJsonObj["prefill_time"] = ...firstTokenCost;
tmpJsonObj["decode_time_arr"] = ...decodeTime;
```

**结论**：**无需 msprof** 即可从 API 响应直接读取 **每步 batch_size 与 queue_wait_time**——这是 Exp05 验证 H5a/H6a 的首选路径。

---

## 4. Scheduler 深度解析：吞吐平台化的第一层控制器

### 4.1 配置语义（Case01）

| 配置项 | Case01 值 | 源码作用 |
|---|---|---|
| `maxBatchSize` | **4** | decode 轮 `SchedulingBudget` 的 seq 上限 |
| `maxPrefillBatchSize` | **4** | prefill 轮 batch 上限 |
| `maxQueueDelayMicroseconds` | **5000** | PD 混布 wait-for-batch 窗口（μs） |
| `cacheBlockSize` | **128** | KV block 粒度（tokens） |
| `maxSeqLen` | 16384 | 单序列长度上限 |

默认仓库 `config.json` 中 `maxBatchSize=200`，Case01 **刻意或部署模板** 设为 4——这是 Q05 的核心变量。

### 4.2 `maxQueueDelayMicroseconds` 与 batch 形成

`WaitingAvoidDummyBatch` 在 prefill-first 策略下：

```cpp
size_t waitTimes = schedulerConfig_->maxQueueDelayMicroseconds / 1000;  // ms
for (size_t i = 0; i < waitTimes; i++) {
    if (waiting_.Size() < schedulerConfig_->maxPrefillBatchSize) {
        std::this_thread::sleep_for(std::chrono::milliseconds(PREFILL_SCHEDULER_SLEEP_INTERVAL));
    } else {
        break;
    }
}
```

**结论**：5ms 窗口内 scheduler 可能 **主动 sleep** 以凑 prefill batch，减少 dummy batch。该机制主要影响 **prefill 阶段 batch 形成与尾延迟**（H6b），与 decode TPOT 平台化的关系 **待 trace 验证**。

### 4.3 动态 batch size（Case01 可能未开启）

`DynamicBatchSize::ApplyDynamicBatchSize` 在 `role == Role::PnD && dynamicBatchSizeEnable` 时 **运行时修改** `schedulerConfig_->maxBatchSize`：

```cpp
// dynamic_batch_size.cpp
if (role == Role::PnD && schedulerConfig_->dynamicBatchSizeEnable) {
    AdjustBatchSize(...);  // 可能将 maxBatchSize 设为 lowerBound（默认 3）
}
```

**不确定性**：Case01 `env.md` 未列出 `dynamicBatchSizeEnable`。若未开启，则 decode batch **静态封顶于 config 的 4**；若开启，还需读 `[DynamicBatchSize|DP...]` 日志。**待确认 config 完整字段**。

### 4.4 Scheduler 可观测日志格式

每轮调度结束（条件触发）：

```text
[Scheduler|Schedule-scheduling] DP RankId: 0. After Backfill,
  running size: X; waiting size: Y; swapped size: Z;
  batch size: B; transferring size: T;
  schedule forwardMode: F; PD PriorityType: P
```

Engine 层：

```text
[LlmEngine|Request-Response] DP RankId: 0. Response generated,
  requestId: ..., batchsize: B, total decoded tokens: ...
```

**工程建议**：Exp05 验证步骤 2 应 **并行 grep 上述两类日志**，按 C=8/16/50 采样，统计 decode 轮 `batch size` 分布与 `waiting size` 趋势。

---

## 5. KV Cache 与内存：为何 decode 常是 memory + scheduling bound

### 5.1 Block 级 KV 管理

MindIE C++ 侧使用 `BlockSpaceManager` 管理 KV block 分配；Python 侧 `KVCachePool` 在 `GeneratorTorch.update_cache_policy` 中分配 NPU block：

```python
# generator_torch.py
self.cache_pool = KVCachePool(kvcache_settings, self.device, ...)
self.cache_pool.allocate_npu_kvcache()
```

Case01：`cacheBlockSize=128`，与 vLLM block size 概念类似。

### 5.2 KV 与并发关系

**结论**（机制层，非 Case01 实测）：

- 每增加 1 条 active decode seq，KV 占用随序列长度线性增长；
- `maxBatchSize=4` 同时限制 **compute batch** 与 **每步 KV 读取宽度**；
- 当 decode TPS 平台化时，NPU 可能 **未饱和**（Case01 手工记录 MindIE NPU 42–64% vs vLLM 113621 ~25%）——但这 **不能** 推出「增大 batch 即可线性提速」，因为 scheduler 硬 cap 在 4。

**待验证**：进程级 msprof 在 C=8 下 AI Core Busy 是否显著低于 C=4 单请求场景。

---

## 6. Prefill vs Decode：MindIE 中的两种 ForwardMode

| 阶段 | Scheduler 预算字段 | 计算特点 | Case01 现象 |
|---|---|---|---|
| Prefill | `maxPrefillBatchSize` | 多 token 一次 forward | 高 C 时 TTFT 升至 2.3s → prefill 排队 |
| Decode | `maxBatchSize` | 每 seq 1 token | TPS ~125 平台；TPOT 随 C 上升 |

源码中 `ForwardMode` 决定 budget 选择（§3.2）。xperf 中 **TPOT 平台 ~390ms 但 TTFT 仍升** 说明：高并发 pain **不只在 decode kernel**，prefill 与 decode 在 scheduler 中 **竞争同一 NPU 时间线**。

---

## 7. Case01 Exp05：现象、假设与机制推导

### 7.1 假设表（来自 exp05_mindie_platform.md）

| ID | 假设 | 支持信号 | 需要证据 | 状态 |
|---|---|---|---|---|
| H5a | `maxBatchSize=4` 封顶每步 decode 产出 → Decode TPS 平台 | C≥8 吞吐 ~127 flat | 实际 batch 日志 / API `batch_size` | **机制 plausible，待闭合** |
| H6a | 并发↑ → queue wait↑ → TPOT 上升，非 kernel 变慢 | TPOT∝C | `queue_wait_time` vs `forward` ms | **待闭合** |
| H6b | `maxQueueDelayMicroseconds=5000` 影响 batch 形成 | 配置存在 | scheduler trace / prefill 延迟 | **待闭合** |

### 7.2 H5a 的数量级推导

设：

- 每 decode step 调度 `B` 个 seq（`B ≤ maxBatchSize`）；
- 每 step wall time 为 `T_step`（含 scheduler + forward + sample）；
- 系统 Decode TPS ≈ `B / T_step`（忽略 pipeline 重叠简化）。

若 `B=4`，`T_step≈32ms`（C=4 时 TPOT≈30ms 量级），则 TPS ≈ **125 tokens/s**——与 C=8–100 观测 **126→124** 一致。

**结论**：平台化 **不要求** kernel 变慢；**固定 B + 近似常数 T_step** 即可解释 Q05。

**不确定性**：尚未证明运行时 `B` 恒为 4（可能动态 batch、dummy batch、PD 策略影响）。**必须用日志或 benchmark API 确认**。

### 7.3 H6a 的 TPOT 分解模型

客户端 TPOT 可粗分为：

```text
TPOT_observed ≈ queue_wait_per_step + forward_compute + sample_postprocess + host_overhead
```

源码已定义 `queueWaitTime`（§3.3）。当 C 从 4→8：

- 每步仍产出 ~4 tokens（H5a）；
- 每个请求 **两次才能轮到一次 decode** → queue wait ≈ 2× → TPOT ≈ 2×。

观测：C=4 TPOT 30.2ms → C=8 TPOT 60.8ms（**2.0×**），与 **固定 batch 下排队** 模型一致。

C≥50 时 TPOT ~390ms 平台，可能对应 **saturation**：每请求平均等待 ~`(C/B) * T_step` 量级 stabilizes。

**运行时证据（待采集）**：

```bash
export MINDIE_LLM_BENCHMARK_ENABLE=1
# 解析响应 usage.queue_wait_time 与 benchmark.jsonl 的 forward 字段
```

若 `forward` 基本 flat 而 `queue_wait_time` 随 C 线性升，则 H6a **闭合**。

### 7.4 与 vLLM 141724 的差异说明

vLLM `141724` 通过 `max-num-seqs=128` + FULL graph，使高 C 下 decode batch 可达 16–128，Decode TPS 随 C 扩展至 800+。

MindIE Case01 **无等价 knob**（`maxBatchSize=4`）。因此 Q05/Q06 的根因搜索应在 **MindIE ScheduleConfig + queue 模型**，而非 vLLM graph bucket。

---

## 8. Profiling 方法论：msprof 边界与替代路径

### 8.1 为什么 `msprof --application` 对 MindIE daemon 困难

| 因素 | vLLM | MindIE |
|---|---|---|
| 主执行进程 | 通常单 Python EngineCore | C++ daemon + Python worker |
| Graph 接口 | `torch_npu` + vLLM ACLGraph | ATB `execute_ascend_operator` |
| 内置 trace | vLLM logging + msprof hook | `ms_service_profiler` (MSTX) |
| 编译开关 | Python 侧 | C++ `WITH_PROF` 依赖 CANN 头文件 |

**结论**：对 MindIE 采 application timeline，应优先 **`MIES_PROFILER_MODE=1` + ms_service_profiler 输出**，而非假设 msprof application 与 vLLM 等价。

### 8.2 分层 Profiling 方案（推荐顺序）

#### 层 1：xperf — 回答「快不快」

指标：Decode TPS、TPOT、TTFT、E2E（已有 `mindie.csv`）。

#### 层 2：内置 Benchmark + API — 回答「batch 与 queue 各占多少」

**环境变量**（`environment_variable.md` 表 2–3）：

```bash
export MINDIE_LLM_BENCHMARK_ENABLE=1    # 1=同步(NPU sync); 2=异步
export MINDIE_LLM_BENCHMARK_FILEPATH=/tmp/mindie_benchmark.jsonl
export MIES_PROFILER_MODE=1             # 可选：服务级 MSTX
export MINDIE_LOG_LEVEL=INFO
```

**API 响应字段**（OpenAI chat completions）：

| 字段 | 含义 | 源码 |
|---|---|---|
| `usage.batch_size` | 该 decode step 实际 batch | `model_exec_output_handler.cpp` |
| `usage.queue_wait_time` | queue wait（μs） | `llm_engine.cpp` |
| `prefill_time` | TTFT 分量 | endpoint metrics |
| `decode_time_arr` | 逐步 decode 耗时 | endpoint metrics |

**benchmark.jsonl 字段**（Python `@timer.track_time`）：

| 字段 | 含义 |
|---|---|
| `preprocess` | 输入组装 ms |
| `forward` | NPU forward ms（含 sync） |
| `sample` | sampling ms |
| `generate_token` | 整步 ms |

**工程步骤**：

1. 重启 MindIE 服务使 env 生效；
2. 跑 xperf C=4,8,16,50 子集；
3. 从响应 JSON 提取 `batch_size` / `queue_wait_time` 分布；
4. 从 `benchmark.jsonl` 画 `forward` vs C 曲线。

#### 层 3：Scheduler / Engine 日志 — 回答「scheduler 看到了什么」

```bash
grep -E 'Schedule-scheduling|Request-Response|DynamicBatchSize' \
  /path/to/mindie/logs/*.log
```

#### 层 4：`/metrics-json` — 回答「服务是否堆积」

```bash
curl -s http://<host>:<port>/metrics-json
```

返回：TTFT/TBT 滑动平均、**正在等待请求数**、剩余 NPU block（见 `http_handler.cpp` `GET /metrics-json`）。

#### 层 5：进程级 msprof — 回答「NPU 是否未满」

```bash
# attach Python worker，非 application API
msprof --application=0 --output=/tmp/msprof_mindie \
  --pid=$(pgrep -f 'mindie.*python' | head -1)
```

**结论边界**：可得 AI Core Busy、Task Duration/Wait、HBM 带宽；**不能**直接给出 Python 函数级 timeline。用于验证「TPS 平台时 NPU 是否闲置」。

#### 层 6：ATB 离线 profiling — kernel baseline only

```bash
export ATB_PROFILING_ENABLE=1
export PROFILING_FILEPATH=/path/to/profiling
export PROFILING_LEVEL=Level0
# 离线 run_pa.py，非 serving 路径
```

底层调用 `torch_npu.profiler.profile()`（`examples/atb_models/examples/run_pa.py`）。**不能**代表 MindIE 多进程 serving 开销，仅用于 **算子/kernel 上限** 参考。

另有 `ATB_LLM_BENCHMARK_ENABLE=1` → `benchmark.csv`（首 token / 增量 token / E2E），同样为 **离线** 路径。

### 8.3 msprof 指标读法（MindIE 场景复用）

即使只有 device 级 msprof，下列指标仍有效（详见 Case01 `analysis/tech.md`）：

| 指标 | 含义 | MindIE Exp05 用途 |
|---|---|---|
| AI Core Busy | 计算单元活跃比例 | C=8 平台 TPS 时是否 < 50% |
| Task Duration vs Task Wait | 计算 vs 等待 | Host/sync 是否主导 |
| HBM Read/Write | 内存带宽 | decode memory-bound 参考 |
| ModelExecute 计数 | graph launch 次数 | 与 vLLM 不同，无直接 PIECEWISE/FULL 日志 |

**禁止过度解读**：MindIE 无 `CASE01_PROFILE` 等价物；**不能**将 vLLM 的 `path=replay` 计数逻辑移植到 MindIE。

---

## 9. 可执行验证计划（Exp05 闭环）

对应 `exp05_mindie_platform.md` §4：

| 步骤 | 动作 | 预期产出 | 闭合问题 |
|---|---|---|---|
| 1 | xperf 曲线 | 已完成 `mindie.csv` | Q05/Q06 现象 |
| 2 | 开启 benchmark + grep scheduler 日志 | batch 分布、waiting size | H5a |
| 3 | 解析 API `queue_wait_time` + jsonl `forward` | queue vs compute 分解 | H6a |
| 4 | 进程级 msprof C=8 | AI Core Busy | NPU 是否未满 |
| 5 | 对照 `scheduler.cpp` + 部署 config | `maxBatchSize` 语义文档化 | H5a 机制 |

**最小实验命令**：

```bash
export MINDIE_LLM_BENCHMARK_ENABLE=1
export MINDIE_LLM_BENCHMARK_FILEPATH=/tmp/mindie_benchmark.jsonl
export MIES_PROFILER_MODE=1
export MINDIE_LOG_LEVEL=INFO
# 重启 mindieservice 后跑 xperf C=8,16,50
```

---

## 10. 已知边界与未闭合问题

### 10.1 已证实（有 xperf 数据）

- C≥8 Decode TPS 平台 ~125 tokens/s；
- TPOT 随 C 近似线性恶化至 ~390ms 平台；
- 高 C 下 TTFT 与 TPOT **分离恶化**；
- MindIE 与 vLLM 141724 在高 C 下 **机制不可混谈**。

### 10.2 源码支持但未 runtime 闭合

- decode batch 受 `maxBatchSize` budget 限制；
- `queueWaitTime` 定义明确，可经 API 回传；
- 内置 benchmark 与 MSTX profiler 集成就绪。

### 10.3 仍开放

| 问题 | 原因 |
|---|---|
| 运行时 batch 是否恒为 4 | 缺 scheduler/benchmark 日志 |
| `forward` ms 是否随 C 变化 | 缺 `benchmark.jsonl` |
| `dynamicBatchSizeEnable` 是否开启 | config 未完整导出 |
| MindIE C=8 NPU Busy vs vLLM | 缺 MindIE msprof 原始数据 |
| ATB kernel vs scheduler 谁主导 TPOT 平台 | 需 queue/compute 分解 |

### 10.4 严谨表述模板（供 report 引用）

> MindIE 在 Case01 下呈现 decode 吞吐平台化与 TPOT 恶化。从 `Scheduler::Schedule` 源码看，decode 轮 batch 受 `maxBatchSize` 约束；结合 `maxBatchSize=4` 与观测 ~125 tokens/s，**机制上存在一致性**。然而 **运行时 batch 分布与 queue/compute 分解尚未采集**，故 H5a/H6a 仍为 **待验证假设**，不可表述为「已证实根因」。

---

## 11. 与 vLLM 方法论的对照总结

| 分析阶段 | vLLM (Case01) | MindIE (Case01) |
|---|---|---|
| 业务指标 | xperf | xperf ✓ |
| 调度证据 | `CASE01_PROFILE` log | scheduler INFO 日志 + API `batch_size` |
| 执行路径 | FULL/PIECEWISE/replay | ATB graph（黑盒度更高） |
| Application profile | msprof --application | ms_service_profiler + benchmark |
| Device profile | msprof AI Core Busy | 进程级 msprof（待采） |
| 吞吐上限 knob | max-num-seqs | maxBatchSize |

**核心方法论不变**：

```text
xperf 判断「快不快」
  → scheduler/benchmark 判断「batch 与 queue」
  → forward 计时判断「compute 是否变慢」
  → msprof 判断「NPU 是否忙」
```

MindIE 只是 **第二层证据来源不同**，不能跳过直接 msprof。

---

## 12. 参考资料

| 资源 | 路径 |
|---|---|
| MindIE-LLM 源码 | `src/MindIE-LLM/` |
| 环境变量官方说明 | `src/MindIE-LLM/docs/zh/user_guide/user_manual/environment_variable.md` |
| Case01 环境 | `05_cases/case01_qwen3_8b_dense/env.md` |
| Exp05 实验卡 | `05_cases/case01_qwen3_8b_dense/experiments/exp05_mindie_platform.md` |
| vLLM 性能深潜（对照） | `05_cases/case01_qwen3_8b_dense/analysis/tech.md` |
| 源码索引 | `docs/source_index_for_article.md` |
| AI 写作规范 | `docs/ai_writer_instructions.md` |

---

*文档版本：2026-06-07 · 基于 `src/MindIE-LLM` 仓库当前可见源码 · Case01 xperf `112524`*
