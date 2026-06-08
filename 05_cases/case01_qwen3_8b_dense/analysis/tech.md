# 从 xperf 到 msprof：一次 Ascend vLLM Decode 性能瓶颈定位实战

> **模型**：Qwen3-8B Dense  
> **硬件**：Atlas 800I A2 / Ascend 910B4 / HBM 32GB / TP=1  
> **推理框架**：Ascend vLLM / MindIE  
> **分析对象**：`FULL_DECODE_ONLY` Graph、`max-num-seqs`、AI Core Busy、Host Runtime 开销、NPU Timeline  
> **数据日期**：2026-06-05 ~ 2026-06-06  
> **作者视角**：推理引擎性能工程师

---

## 摘要

大模型推理性能分析最容易掉进两个误区：

1. 只看业务侧指标，例如 QPS、Decode TPS、TPOT，却不知道瓶颈在 Host、Runtime 还是 NPU；
2. 只看 Profile Timeline 上的彩色块、`NOTIFY_WAIT`、stream 数量，却不知道这些底层现象如何映射到吞吐变化。

本文以一次真实的 Ascend vLLM 性能定位为例，展示如何从：

```text
xperf 压测指标
  ↓
vLLM 调度与 Graph 日志
  ↓
CANN API 统计
  ↓
msprof 算子统计
  ↓
MindStudio Timeline
  ↓
AI Core Busy / Overlap Analysis
```

逐层下钻，闭合一次完整的性能因果链。

在 Qwen3-8B / 910B4 / TP=1 场景下，我们对比了三组 Ascend vLLM 配置：

| test_id | 配置 | 目的 |
|---|---|---|
| `113621` | 无 `compilation-config`，`max-num-seqs=8` | baseline |
| `121746` | 13-bucket + `FULL_DECODE_ONLY`，`max-num-seqs=8` | 验证 Graph |
| `141724` | 同样开启 Graph，`max-num-seqs=128` | 验证更大 decode batch 上限 |

核心结论如下：

1. **`FULL_DECODE_ONLY` 带来的 14% Decode TPS 提升，不是因为 batch 变大，而是因为 decode 执行路径从 PIECEWISE 子图碎片 execute 收敛为 FULL graph replay。**

   在 `113621 → 121746` 中，scheduler decode batch 分布几乎相同，但：

   ```text
   aclmdlRIExecuteAsync: 9611 次 → 326 次
   ModelExecute:        9754 次 → 333 次
   StreamSynchronize:   9754 次 → 333 次
   AI Core Busy:        25% → 31%
   Decode TPS:          86.78 → 99.25
   ```

   这说明收益来自 **Host execute/sync 开销下降 + NPU 计算密度提升**。

2. **`max-num-seqs=128` 的主路径收益来自高并发下扩大 decode active sequence 上限，使调度可以命中更大 graph bucket。**

   在 C≥16 时，`max-num-seqs=8` 会把 decode batch 卡在 8；而 `max-num-seqs=128` 允许 batch 命中 16/32/64/128 等更大 bucket，从而显著提升 NPU 利用率和 Decode TPS。

3. **C=8 下 `121746 → 141724` 仍出现明显 TPS 差异，这是一个更底层的运行时行为差异。**

   两者 scheduler batch 都主要为 8，且都走 FULL graph replay，但：

   ```text
   Decode TPS:   99.25 → 145.33
   AI Core Busy: 31%   → 50%
   MatMul calls/s: 1934 → 3321
   ```

   说明 `141724` 在相同 wall time 内让 NPU 完成了更多有效计算。这个现象已被 msprof 证实存在，但根因仍需继续结合 graph capture、workspace、runtime replay、Timeline gap 等进一步验证。

除了 case 结论，本文更重要的是给出一套可复用的方法论：

> **先用 xperf 判断“快不快”，再用调度日志判断“走哪条路径”，最后用 msprof 判断“时间花在哪、NPU 到底有多忙”。**

---

# 1. 测试背景

## 1.1 硬件与模型

| 项目 | 值 |
|---|---|
| 服务器 | Atlas 800I A2 |
| NPU | Ascend 910B4 |
| HBM | 32GB / 卡 |
| 单卡带宽 | 约 800GB/s |
| 模型 | Qwen3-8B Dense |
| Tensor Parallel | TP=1 |
| max model len | 16384 |
| workload | xperf `i20-o10` |
| 输入长度 | 20 tokens |
| 输出长度 | 10 tokens |

本文聚焦 decode 阶段，因为 i20-o10 是一个短输入、短输出 workload，单次请求 prefill 很轻，decode 调度与执行开销对整体吞吐影响明显。

---

## 1.2 软件与引擎

| 组件 | 版本 |
|---|---|
| vLLM | `0.18.0+empty` |
| vllm-ascend | `0.18.0rc1` |
| MindIE | 默认 ATB backend |
| CANN / torch-npu | 待补充 |

---

## 1.3 四组实验配置

| test_id | 引擎 | 关键配置 |
|---|---|---|
| `112524` | MindIE | `maxBatchSize=4` |
| `113621` | Ascend vLLM | 无 `compilation-config`，`max-num-seqs=8` |
| `121746` | Ascend vLLM | 13 bucket + `FULL_DECODE_ONLY`，`max-num-seqs=8` |
| `141724` | Ascend vLLM | 同 121746，`max-num-seqs=128` |

本文重点讨论三组 vLLM 配置：

```text
113621 → 121746：唯一变量是是否开启 FULL_DECODE_ONLY Graph
121746 → 141724：唯一变量是 max-num-seqs 8 → 128
```

---

## 1.4 `compilation-config`

`121746` 与 `141724` 均开启以下 graph 配置：

```json
{
  "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 40, 48, 64, 80, 96, 112, 128],
  "cudagraph_mode": "FULL_DECODE_ONLY"
}
```

需要特别注意：

- `121746` 的 `max-num-seqs=8`，所以实际 decode batch 不会超过 8；
- 因此 bucket 中的 `16/32/64/128` 在 `121746` 中理论上不可达；
- 只有 `141724` 的 `max-num-seqs=128` 才有机会命中更大的 graph bucket。

---

# 2. 为什么仅看 xperf 不够？

xperf 能回答：

```text
系统快不快？
吞吐是多少？
TPOT 多少？
P99 是否变差？
```

但它不能回答：

```text
为什么快？
为什么慢？
是 Host 慢？
是 Graph 没命中？
是 NPU 没吃饱？
是 batch 太小？
是 stream 同步太多？
是 kernel 本身慢？
还是 HBM / KV cache 卡住？
```

比如我们观察到：

| 对比 | Decode TPS 变化 |
|---|---:|
| `113621 → 121746` | 86.78 → 99.25，提升约 14% |
| `121746 → 141724` | 99.25 → 145.33，提升约 46% |

只看这张表，可能会猜：

```text
是不是 batch 变大了？
是不是 graph bucket 命中了？
是不是 NPU 利用率更高了？
是不是 Host sync 少了？
```

但这些都是假设，必须靠 profile 和日志验证。

---

# 3. 读懂 Ascend 推理 Profile：三层执行模型

在进入 case 之前，先建立一个基础模型。

一次 vLLM decode step 可以粗略抽象为：

```text
vLLM Scheduler
  ↓
ModelRunner / Graph Dispatcher
  ↓
CANN ACL / Runtime API
  ↓
Ascend Stream Task Queue
  ↓
AI Core / HBM / DMA 执行
  ↓
Event / Notify / Sync
  ↓
Sampling / Request 状态更新
  ↓
下一次 decode step
```

对应到 MindStudio Timeline，大致可以分为三层。

---

## 3.1 Host Thread 层

Timeline 上方通常能看到：

```text
Thread xxxx
  CANN
    acl
    runtime
```

这代表 Host 侧调用栈，主要包括：

- kernel launch
- graph replay
- stream synchronize
- event synchronize
- memory copy
- CANN runtime 调度
- ACL API 调用

这里回答的问题是：

> Host 是否在频繁下发、同步、等待？

典型关注 API：

| API | 含义 |
|---|---|
| `aclmdlRIExecuteAsync` | 执行 runtime instance / graph |
| `ModelExecute` | 模型执行封装 |
| `LaunchKernelV2` | kernel launch |
| `StreamSynchronize` | 等待 stream 完成 |
| `EventSynchronize` | 等待 event 完成 |
| `aclmdlRICaptureGetInfo` | graph/capture 相关信息查询 |
| `RICaptureTaskUpdate*` | graph task update 相关操作 |

---

## 3.2 Ascend Hardware / Stream 层

Timeline 下方通常看到：

```text
Ascend Hardware
  Stream 0
  Stream 2
  Stream 5
  Stream 36
  ...
```

这一层代表 device 侧真正执行的任务，包括：

- MatMul
- Attention
- MLP
- Norm
- Copy
- Notify
- Event
- Wait

这里回答的问题是：

> NPU 是否持续执行？kernel 是否细碎？stream 之间是否有大量空洞？

---

## 3.3 Overlap Analysis 层

MindStudio 里还有一层非常关键：

```text
Overlap Analysis
  Computing
  Communication
  Communication(Not Overlapped)
  Free
```

这层是硬件资源视角的汇总。

| 项 | 含义 |
|---|---|
| `Computing` | NPU 正在执行计算类 task |
| `Communication` | 正在执行通信或搬运类 task |
| `Communication(Not Overlapped)` | 通信没有被计算覆盖，可能在关键路径上 |
| `Free` | NPU 硬件视角下没有有效计算或通信任务 |

一句话：

> **Overlap Analysis 是判断 NPU 是否被喂饱的关键视图。**

---

# 4. AI Core Busy：如何理解 NPU 计算利用率

## 4.1 AI Core Busy 是什么？

`AI Core Busy` 可以理解为：

> Profile 窗口内，AI Core 执行计算类 task 的累计时间。

它不是 Host API 耗时，也不是单个 kernel 耗时，而是硬件计算资源真正被计算任务占用的时间。

本文使用下面的近似计算：

```text
AI Core Busy Ratio = AI_CORE busy time / profile window duration
```

例如 profile 窗口约为 31 秒：

```text
113621:
AI_CORE busy = 7.62s
Busy Ratio = 7.62 / 31 ≈ 24.6%

121746:
AI_CORE busy = 9.63s
Busy Ratio = 9.63 / 31 ≈ 31.1%

141724:
AI_CORE busy = 15.46s
Busy Ratio = 15.46 / 31 ≈ 49.9%
```

因此可以写成：

| 配置 | AI_CORE busy | 估算 Busy Ratio |
|---|---:|---:|
| `113621` | 7.62s | 25% |
| `121746` | 9.63s | 31% |
| `141724` | 15.46s | 50% |

---

## 4.2 AI Core Busy 和 npu-smi 利用率一样吗？

不完全一样。

`npu-smi` 利用率通常是运行时采样指标，例如每 1 秒采样一次设备活跃度。  
msprof 的 AI Core Busy 更接近 profile 期间计算 task 的累计时间占比。

两者趋势应该一致，但数值可能不同，因为：

- 采样窗口不同；
- 统计口径不同；
- npu-smi 可能是设备级综合活跃度；
- msprof 可能更偏 AI Core 计算 task；
- 通信、DMA、Vector、AICPU 等资源可能有不同统计方式；
- profile 范围、预热、收尾都会影响结果。

所以本文中：

> AI Core Busy Ratio 用于近似判断 NPU 计算资源忙碌程度，不直接等同于 npu-smi 实时利用率。

---

## 4.3 AI Core Busy 低通常意味着什么？

AI Core Busy 低不一定是算子慢，更多时候说明：

> NPU 没有持续收到足够大的计算任务。

常见原因包括：

| 原因 | Timeline 表现 | 典型优化方向 |
|---|---|---|
| batch 太小 | kernel 短，Free 多 | 提高并发、增大 `max-num-seqs` |
| Host launch 开销大 | ACL/runtime 密集，stream 空洞多 | Graph replay |
| 同步过多 | `StreamSynchronize` / `EventSynchronize` 多 | 减少同步点、异步化 |
| 请求供给不足 | step 间大段 Free | 增大压测压力 |
| sampling / scheduler 慢 | Host 忙，NPU Free | 优化 Host 路径 |
| memory-bound | AI Core 不满但 HBM 忙 | 优化 KV cache / attention |

在本文 case 中：

- `113621` 主要问题是 **PIECEWISE 子图碎片 execute + Host execute/sync 开销高**；
- `121746` 通过 Graph replay 改善了执行密度，但 `max-num-seqs=8` 仍限制 decode batch；
- `141724` 显著提高了 AI Core Busy，但 C=8 下额外收益的根因仍需继续深挖。

---

# 5. Task Duration 与 Task Wait：最容易误读的指标

在 `op_summary` 中，常见两个重要时间：

| 指标 | 含义 |
|---|---|
| `Task Duration` | 当前 task 自身在 device 上执行了多久 |
| `Task Wait Time` | 当前 task 开始前，相邻 task 之间的空档 |

可以用公式理解：

```text
上一 task start = T1
上一 task duration = D1
当前 task start = T2

Task Wait ≈ T2 - (T1 + D1)
```

也就是说：

```text
Task Wait = 上一个 task 结束后，到当前 task 开始前，中间空了多久
```

它不是：

```text
当前算子的内部执行时间
```

也不是：

```text
当前算子的排队耗时
```

---

## 5.1 为什么 FULL graph 后 Task Wait 可能变大？

这点非常重要。

在 PIECEWISE 模式下：

```text
一个 decode step 被拆成很多小 execute
wait 被分散到很多小片段里
```

在 FULL graph replay 模式下：

```text
一个 decode step 被打成一次 graph replay
step 与 step 之间的 scheduler / sampling / replay 间隔
可能被归因到下一步第一个 task 的 wait 上
```

所以可能出现：

```text
Task Wait 变大
但 Decode TPS 也提升
```

这并不矛盾。

在本文中，Attention 的 wait 分布如下：

| 配置 | duration avg | wait p50 | wait p90 |
|---|---:|---:|---:|
| `113621` | 31.7µs | 27.6µs | 79.7µs |
| `121746` | 33.1µs | 597.4µs | 2025µs |
| `141724` | 21.6µs | 2.1µs | 1028µs |

如果只看：

```text
121746 wait p50 = 597.4µs
```

可能会误判：

```text
Attention 变慢了
```

但实际上：

```text
Attention duration avg: 31.7µs → 33.1µs
Decode TPS: 86.78 → 99.25
```

说明 attention kernel 本身并没有显著变慢，系统整体还更快了。

正确解读是：

> FULL graph 模式下，部分 step 间空档被归因到了后续 task 的 wait 上；Task Wait 不能单独作为算子性能变差的证据。

---

# 6. `NOTIFY_WAIT` / `EVENT_WAIT`：同步不一定是瓶颈

在 Ascend Timeline 中，`NOTIFY_WAIT` 和 `EVENT_WAIT` 很常见。它们通常表示 stream 之间的同步。

可以粗略类比为：

```text
Stream A:
  compute kernel
  record event / notify

Stream B:
  wait event / notify
  continue compute
```

Timeline 可能显示为：

```text
Stream 2:  NOTIFY_WAIT ------------------------
Stream 36:       MatMul / Attention / MLP
```

---

## 6.1 `NOTIFY_WAIT` 很长是不是坏事？

不一定。

关键看等待期间 NPU 是否还在计算。

| 现象 | 解释 |
|---|---|
| `NOTIFY_WAIT` 很长，同时 Overlap 是 `Computing` | 某个 stream 在等，但其他 stream 仍在算，通常不是主要瓶颈 |
| `NOTIFY_WAIT` 很长，同时 Overlap 是 `Free` | 整个 NPU 都在等，是真空泡 |
| `EVENT_WAIT` 增多，但 TPS 提升 | graph replay 后同步结构更集中，不一定是坏事 |
| `EVENT_WAIT` 增多，Free 增多，TPS 下降 | 同步可能成为瓶颈 |

---

## 6.2 为什么 121746 的 `NOTIFY_WAIT` 更明显？

`121746` 开启了 `FULL_DECODE_ONLY`。

执行路径从：

```text
PIECEWISE 子图 execute
```

变为：

```text
FULL graph replay
```

原来分散在多个小子图和多条 stream 上的同步，会在 graph replay 中变成更固定、更集中的同步编排。

所以你会看到：

```text
NOTIFY_WAIT / EVENT_WAIT 更集中、更长、更明显
```

这不是退化的充分证据。

真正要问的是：

```text
这些 wait 期间，Overlap Analysis 是 Computing 还是 Free？
```

---

# 7. Stream 数量：多不等于好，少也不等于差

在无 graph 或 PIECEWISE graph 模式下，decode step 可能被拆成很多子图：

```text
decode step
  ├── execute subgraph 1
  ├── execute subgraph 2
  ├── execute subgraph 3
  └── ...
```

不同子图可能对应不同 stream / event / task queue。

Timeline 上看起来就是：

```text
很多 stream 上都有零散彩色块
```

这不一定是好事，反而可能代表执行碎片化。

---

## 7.1 本 case 中的 stream 变化

| 配置 | 活跃 Stream 数 |
|---|---:|
| `113621` | 38 |
| `121746` | 2 |
| `141724` | 2 |

如果只看 stream 数量，可能会误判：

```text
38 个 stream 并行度更高，2 个 stream 并行度更低
```

但结合业务指标：

```text
113621 Decode TPS = 86.78
121746 Decode TPS = 99.25
141724 Decode TPS = 145.33
```

可以看到，stream 数量减少并没有导致性能下降。

相反，它和这些现象同时出现：

```text
RIExecute 次数下降
ModelExecute 次数下降
StreamSynchronize 次数下降
AI Core Busy 提升
Decode TPS 提升
```

所以这里的 stream 收敛应解释为：

> FULL graph replay 将原来碎片化的执行流收敛为更固定的执行图，降低了 Host execute / sync 开销。

---

# 8. 推荐的 Profile 阅读顺序

不要一上来就看 Timeline。

Timeline 信息密度太高，很容易被 `NOTIFY_WAIT`、stream 数量、彩色块误导。

推荐顺序：

```text
Step 1: xperf
Step 2: CASE01_PROFILE 运行时日志
Step 3: msprof API 统计
Step 4: msprof op_statistic / AI Core Busy
Step 5: op_summary 的 Duration / Wait
Step 6: MindStudio Timeline
```

---

## Step 1：xperf 判断症状

看：

- Decode TPS
- TPOT
- E2E latency
- P95/P99
- 成功率
- 并发扩展曲线

它回答：

```text
快不快？
用户侧指标是否改善？
```

---

## Step 2：运行时日志判断执行路径

看：

- scheduler batch 分布
- `num_scheduled_reqs`
- prefill / decode step 数
- graph dispatch mode
- `FULL` / `PIECEWISE` / `NONE`
- `eager` / `capture` / `replay`

它回答：

```text
是不是 batch 变了？
是不是 graph 命中了？
是不是 fallback 了？
```

---

## Step 3：API 统计判断 Host 开销

看：

- `aclmdlRIExecuteAsync`
- `ModelExecute`
- `LaunchKernelV2`
- `StreamSynchronize`
- `EventSynchronize`

它回答：

```text
Host 是否在频繁 execute / sync / launch？
```

---

## Step 4：AI Core Busy 判断 NPU 是否更忙

看：

- AI_CORE busy time
- MatMul 总时长 / 调用次数
- Attention 总时长 / 调用次数
- Computing / Free 占比

它回答：

```text
NPU 是否真的做了更多有效计算？
```

---

## Step 5：Duration / Wait 判断算子慢还是空档多

看：

- Task Duration
- Task Wait
- p50 / p90 / p99
- wait 是否集中在某类 task 前

它回答：

```text
是算子本身慢，还是算子之间空档多？
```

---

## Step 6：Timeline 定位空洞位置

最后看 Timeline：

- stream 是否连续
- kernel 是否细碎
- `NOTIFY_WAIT` 期间是否 Computing
- Free 出现在 step 内还是 step 间
- Host thread 是否在 sync
- 关键 MatMul shape 是否符合 batch 预期

它回答：

```text
空洞具体出现在时间线的哪里？
```

---

# 9. Case 一：`113621 → 121746`，为什么 Graph 带来 14% 提升？

## 9.1 业务侧现象

在 C=8、i20-o10 下：

| 配置 | Decode TPS | TPOT |
|---|---:|---:|
| `113621` | 86.78 | 0.0641s |
| `121746` | 99.25 | 0.0576s |

Decode TPS 提升约：

```text
(99.25 - 86.78) / 86.78 ≈ 14.4%
```

表面上看，开启 `FULL_DECODE_ONLY` Graph 有收益。

但收益来自哪里？

---

## 9.2 先排除 batch 变化

运行时日志显示，两者 C=8 下 scheduler decode batch 分布几乎相同：

| `num_scheduled_reqs` | `113621` | `121746` |
|---:|---:|---:|
| 8 | 96 | 96 |
| 7 | 11 | 11 |
| 4 | 8 | 8 |

这说明：

> `121746` 的 14% 提升不是因为 scheduler 凑出了更大的 decode batch。

---

## 9.3 执行路径发生了变化

关键差异在 graph dispatch：

| 配置 | decode dispatch mode |
|---|---|
| `113621` | `PIECEWISE ×117`，`FULL ×0` |
| `121746` | `FULL ×220`，`PIECEWISE ×0` |

这意味着：

```text
113621:
decode step 被拆成多个 piecewise 子图执行

121746:
decode step 进入 FULL graph replay
```

---

## 9.4 PIECEWISE 模式下发生了什么？

`113621` 可以简化为：

```text
decode step
  ├── execute subgraph 1
  ├── sync / event
  ├── execute subgraph 2
  ├── sync / event
  ├── execute subgraph 3
  ├── sync / event
  └── ...
```

对应到 msprof：

| 指标 | `113621` |
|---|---:|
| `aclmdlRIExecuteAsync` | 9611 次 |
| `ModelExecute` | 9754 次 |
| `StreamSynchronize` | 9754 次 |
| 活跃 Stream 数 | 38 |
| AI Core Busy | 7.62s / 31s = 25% |
| Decode TPS | 86.78 |

这说明：

> Host 在频繁 execute / sync，NPU 侧执行被切成很多小片段，导致 AI Core 不能持续忙起来。

---

## 9.5 FULL graph replay 后发生了什么？

`121746` 可以简化为：

```text
decode step
  └── graph replay
        ├── MatMul
        ├── Attention
        ├── MLP
        ├── Norm
        └── Event / Notify 编排
```

msprof 显示：

| 指标 | `113621` | `121746` | 变化 |
|---|---:|---:|---:|
| `aclmdlRIExecuteAsync` | 9611 | 326 | -96.6% |
| `ModelExecute` | 9754 | 333 | -96.6% |
| `StreamSynchronize` | 9754 | 333 | -96.6% |
| 活跃 Stream 数 | 38 | 2 | 收敛 |
| AI Core Busy | 7.62s | 9.63s | +26% |
| Decode TPS | 86.78 | 99.25 | +14% |

这是一条很清晰的因果链：

```text
FULL_DECODE_ONLY
  → PIECEWISE execute 减少
  → Host execute/sync 次数大幅下降
  → stream 执行更规整
  → AI Core Busy 提升
  → Decode TPS 提升
```

---

## 9.6 MatMul / RIExecute 比值进一步验证

| 配置 | MatMul 次数 | RIExecute 次数 | MatMul / RIExecute |
|---|---:|---:|---:|
| `113621` | 46,922 | 9,611 | 4.9 |
| `121746` | 59,564 | 326 | 182.7 |

这个比值说明：

- `113621` 中，每次 execute 打包的计算量较少；
- `121746` 中，一次 graph replay 打包了更多计算 task；
- Host execute 粒度明显变粗，执行密度提升。

> 注：如果报告中需要保留更精确的分组口径，应说明 MatMul 统计口径是否按算子类型、子算子、kernel 名称过滤，避免不同 CSV 聚合方式导致比值歧义。

---

## 9.7 Q03 结论

`113621 → 121746` 的收益主因不是 batch，而是执行路径：

```text
PIECEWISE 子图碎片 execute
  ↓
FULL_DECODE_ONLY graph replay
```

最终表现为：

```text
Host execute/sync 开销下降
NPU stream 空洞减少
AI Core Busy 提升
Decode TPS 提升
```

这是一个强闭合结论，因为它同时被三层证据支持：

| 层级 | 证据 |
|---|---|
| xperf | Decode TPS +14% |
| 运行时日志 | batch 分布相同，dispatch 从 PIECEWISE 变 FULL |
| msprof | RIExecute / ModelExecute / Sync 次数大幅下降，AI Core Busy 提升 |

---

# 10. Case 二：`121746 → 141724`，`max-num-seqs=128` 改变了什么？

## 10.1 高并发下的主路径：扩大 decode batch 上限

`max-num-seqs` 决定 vLLM 中同时处于 active 状态的 sequence 上限。

对于 decode 来说，它直接影响：

```text
每个 decode step 最多能合批多少条 sequence
```

当：

```text
max-num-seqs=8
```

即使外部并发 C=16、C=32、C=100，单步 decode 也最多只能调度 8 条 active sequence。

当：

```text
max-num-seqs=128
```

高并发下 decode batch 就有机会达到：

```text
16 / 32 / 64 / 128
```

并命中更大的 graph bucket。

---

## 10.2 为什么大 batch 对 decode 很重要？

LLM decode 的特点是：

```text
每次只生成一个 token
```

单个 step 的计算粒度天然比 prefill 小。  
如果 batch 很小，kernel 会短而碎：

```text
Host launch 开销占比高
AI Core 吃不满
HBM / KV cache 访问不连续
step 间空洞明显
```

batch 变大后：

```text
MatMul 尺寸更大
Attention / MLP 计算更实
launch overhead 被摊薄
AI Core Busy 提升
```

所以高并发下，`max-num-seqs=128` 的主要收益路径是：

```text
更高 active sequence 上限
  → 更大 decode batch
  → 命中更大 graph bucket
  → 单步计算粒度增大
  → NPU 计算密度提升
  → Decode TPS 提升
```

---

## 10.3 C=8 下的意外现象

更有意思的是：在 C=8 时，`121746` 和 `141724` 的 scheduler batch 分布几乎相同，都主要是 batch=8。

| `num_scheduled_reqs` | `121746` | `141724` |
|---:|---:|---:|
| 8 | 96 | 96 |
| `dispatch FULL` | 220 | 229 |

按直觉，如果 batch 相同、graph mode 相同，性能不应该差太多。

但 xperf 显示：

| 配置 | Decode TPS |
|---|---:|
| `121746` | 99.25 |
| `141724` | 145.33 |

提升约 46%。

---

## 10.4 msprof 显示 NPU 确实更忙

| 指标 | `121746` | `141724` | 变化 |
|---|---:|---:|---:|
| Decode TPS | 99.25 | 145.33 | +46% |
| AI Core Busy | 9.63s | 15.46s | +60% |
| Busy Ratio | 31% | 50% | +19pp |
| MatMul calls/s | 1,934 | 3,321 | +72% |
| Attention 调用数 | 14,789 | 25,367 | +71% |
| Attention avg duration | 33.5µs | 21.6µs | -35% |

这说明：

> `141724` 不是仅仅在 Host 上更忙，而是在相同 profile 窗口内让 AI Core 执行了更多有效计算。

---

## 10.5 但 C=8 根因尚未完全闭合

对于 C≥16，`max-num-seqs=128` 的机制非常清晰：

```text
允许更大 decode batch
```

但对于 C=8，同 batch 下的显著差异仍需要谨慎解释。

目前可确认：

```text
现象存在：141724 在 C=8 下 AI Core Busy 更高，TPS 更高
```

但不能过度下结论说一定是某一个原因。

可能机制包括：

1. **更完整的 graph bucket capture / workspace 布局**
2. **graph task update 行为不同**
3. **async scheduling 队列状态不同**
4. **runtime replay 节奏不同**
5. **profile 窗口中 steady-state 占比不同**
6. **memory locality / cache 行为不同**
7. **scheduler 与 block manager 在较大 `max-num-seqs` 下走了不同路径**

因此对外更严谨的表述是：

> C=8 下 `max-num-seqs=128` 带来的额外提升已由 msprof 证实，但根因仍需继续结合 Timeline、graph capture 日志、workspace、bucket hit、runtime replay 与 memory 行为验证。

---

# 11. Timeline 怎么看：把图上的现象翻译成性能语言

## 11.1 `113621` 的典型形态

`113621` 无 `FULL_DECODE_ONLY`，Timeline 上通常表现为：

```text
CANN / runtime 调用密集
Ascend Hardware 上很多 stream 活跃
kernel 小而碎
stream 之间有明显空洞
Overlap Free 较多
```

性能语言翻译为：

> Host 侧频繁 execute / sync，NPU 任务被切碎，AI Core 不能持续计算。

这对应：

```text
AI Core Busy ≈ 25%
Decode TPS = 86.78
```

---

## 11.2 `121746` 的典型形态

`121746` 开启 FULL graph replay 后，Timeline 上通常表现为：

```text
活跃 stream 数减少
NOTIFY_WAIT / EVENT_WAIT 更明显
计算块更规整
Overlap Computing 增加
但仍有 Free
```

性能语言翻译为：

> graph replay 收敛了执行路径，降低了 Host execute/sync 开销；但由于 max-num-seqs=8，decode batch 仍小，NPU 还没有完全吃满。

这对应：

```text
AI Core Busy ≈ 31%
Decode TPS = 99.25
```

---

## 11.3 `141724` 的预期形态

如果高并发下 `max-num-seqs=128` 生效，Timeline 应该看到：

```text
MatMul shape 的 batch 维度大于 8
例如 [16,4096]、[32,4096]、[64,4096]
Computing 更连续
Free 减少
kernel 块更宽
```

如果仍然只看到 batch=8，但性能提升，则需要进一步分析：

```text
step 间 gap 是否减少？
Host sync 是否变化？
graph replay 是否更密？
Attention duration 是否更低？
HBM / cache 行为是否变化？
```

---

# 12. Profile 中最常见的误读

## 12.1 误读一：`NOTIFY_WAIT` 很长，所以性能差

错误。

正确判断：

```text
NOTIFY_WAIT 期间 Overlap 是 Computing 还是 Free？
```

如果其他 stream 在计算，它只是同步结构的一部分。

---

## 12.2 误读二：stream 越多越好

错误。

本文中：

```text
113621: 38 streams，TPS 最低
121746: 2 streams，TPS 更高
```

stream 多可能代表碎片化，不代表更高利用率。

---

## 12.3 误读三：Task Wait 大，说明算子慢

错误。

Task Wait 是相邻 task 之间的空档，不是当前算子的执行耗时。

判断算子慢不慢，应看：

```text
Task Duration
```

判断系统有没有空泡，应结合：

```text
Task Wait + Timeline gap + Overlap Free + Host API
```

---

## 12.4 误读四：Host API 总耗时只有几百 ms，所以不重要

不一定。

API 总耗时只表示 Host 调用自身消耗的 wall time，不完全代表它对 device 空洞造成的影响。

例如：

```text
RIExecute 总耗时只有几百 ms
```

但如果它发生了近万次，就可能造成大量细碎 execute / sync / stream wait，降低 NPU 计算密度。

所以要同时看：

```text
API time
API count
Timeline gap
AI Core Busy
```

---

## 12.5 误读五：AI Core Busy 低就是算子慢

错误。

AI Core Busy 低更多时候表示：

```text
NPU 没有持续收到足够大的计算任务
```

可能是：

- batch 太小；
- graph 未命中；
- Host 调度慢；
- sampling 慢；
- 请求供给不足；
- 同步点太多；
- kernel launch 过碎。

---

# 13. 数据汇总

## 13.1 xperf Decode TPS @ C=8

| 配置 | test_id | Decode TPS | TPOT | 相对 baseline |
|---|---|---:|---:|---:|
| vLLM baseline | `113621` | 86.78 | 0.0641s | — |
| + Graph | `121746` | 99.25 | 0.0576s | +14% |
| + max-num-seqs=128 | `141724` | 145.33 | 0.0367s | +67% |
| MindIE | `112524` | 126.89 | 0.0787s | +46% vs baseline |

---

## 13.2 msprof 三配置横比，C=8，约 31s

| 维度 | `113621` | `121746` | `141724` |
|---|---:|---:|---:|
| Profile 窗口 | 31s | 31s | 31s |
| AI_CORE busy | 7.62s | 9.63s | 15.46s |
| Busy Ratio | 25% | 31% | 50% |
| MatMul 次数 | 46,922 | 59,564 | 102,165 |
| Attention 次数 | 11,581 | 14,789 | 25,367 |
| 活跃 Stream 数 | 38 | 2 | 2 |
| RIExecute 次数 | 9,611 | 326 | 624 |
| ModelExecute 次数 | 9,754 | 333 | 630 |

---

## 13.3 CANN API 关键项

| API | `113621` | `121746` | `141724` |
|---|---:|---:|---:|
| `aclmdlRIExecuteAsync` | 234ms / 9611 | 10ms / 326 | 17ms / 624 |
| `ModelExecute` | 167ms / 9754 | 7ms / 333 | 12ms / 630 |
| `aclmdlRICaptureGetInfo` | 91ms / 42068 | 14ms / 5980 | 16ms / 6242 |
| `EventSynchronize` | 241ms / 700 | 458ms / 888 | 4282ms / 1540 |
| `StreamSynchronize` | 199ms / 9754 | 26ms / 333 | 2622ms / 630 |
| `LaunchKernelV2` | 565ms / 73545 | 555ms / 57427 | 825ms / 67956 |

---

# 14. 工程结论

## 14.1 `FULL_DECODE_ONLY` 应作为 Ascend vLLM decode 优化的默认方向

证据链完整：

```text
batch 分布不变
dispatch 从 PIECEWISE 变 FULL
RIExecute / ModelExecute / Sync 次数下降约 96%
AI Core Busy 提升
Decode TPS 提升
```

因此，在支持的模型与 shape 范围内，`FULL_DECODE_ONLY` 应优先开启。

---

## 14.2 `max-num-seqs` 不是单纯的显存参数，而是 decode batch 上限参数

它直接影响：

- active sequence 上限；
- decode batch 上限；
- graph bucket 可达范围；
- KV cache 占用；
- 高并发吞吐；
- tail latency 风险。

生产配置中不应盲目设小。

如果 `max-num-seqs` 过小：

```text
外部并发很高
但内部 decode batch 被卡住
NPU 利用率上不去
```

如果设得过大：

```text
KV cache 显存占用增加
排队策略变化
P99 可能恶化
```

因此需要结合 SLA、显存和实际并发设置。

---

## 14.3 AI Core Busy 是判断 NPU 是否吃饱的核心指标之一

本文中：

```text
25% → 31% → 50%
```

基本解释了三组配置性能变化方向。

但 AI Core Busy 不能孤立看，必须结合：

- Decode TPS
- TPOT
- P99
- Overlap Free
- Host API count
- MatMul / Attention 调用数
- Timeline gap

---

## 14.4 Task Wait 不能单独下结论

尤其在 graph replay 模式下，step 间 gap 可能被归因到某些 task 的 wait 上。

正确做法：

```text
Duration 判断算子本身
Wait 判断 task 间空档
Timeline 判断空档位置
Overlap 判断空档时 NPU 是否 Free
```

---

# 15. 后续工作

## 15.1 深挖 C=8 下 `121746 → 141724` 的额外收益

需要补充：

1. 同一稳态窗口的 Timeline 对齐；
2. graph bucket hit 日志；
3. graph capture / replay 日志；
4. workspace 分配与内存布局；
5. HBM / LLC 指标；
6. Attention kernel 具体实现路径；
7. sampling / scheduler 时间；
8. request 生命周期分布。

当前结论应保持为：

> 现象已证实，根因未完全闭合。

---

## 15.2 补充 MindIE msprof

当前 MindIE 只有业务指标和手工 NPU 利用率记录：

```text
MindIE NPU 利用率：42%～64%
vLLM baseline：23%～30%
```

后续应采 MindIE profile，比较：

- AI Core Busy；
- ATB graph 执行形态；
- MatMul / Attention duration；
- stream 数；
- Host API；
- Free 占比；
- maxBatchSize=4 下为何能达到更高利用率。

---

## 15.3 建立自动化 Profile 报告

建议将以下指标自动抽取成统一表格：

```text
xperf:
  QPS / Decode TPS / TPOT / P95 / P99

CASE01_PROFILE:
  batch 分布
  dispatch mode 分布
  graph replay / eager / capture 分布

msprof api_statistic:
  RIExecute
  ModelExecute
  LaunchKernel
  StreamSynchronize
  EventSynchronize

msprof op_statistic:
  AI Core Busy
  MatMul calls / total duration
  Attention calls / total duration

op_summary:
  Duration p50/p90/p99
  Wait p50/p90/p99

Timeline:
  Computing / Free 占比
  active stream 数
  key MatMul shape
```

这样可以把性能定位从“看图猜测”变成“指标驱动”。

---

# 16. Profile 阅读速查表

| 现象 | 不要立刻得出 | 应该进一步看 |
|---|---|---|
| `NOTIFY_WAIT` 很长 | stream 卡住了 | 等待期间 Overlap 是 `Computing` 还是 `Free` |
| stream 数量减少 | 并行度下降 | AI Core Busy、TPS、Graph replay 次数 |
| Task Wait 变大 | 算子变慢 | Task Duration、step gap、API sync |
| Host API 总耗时不高 | Host 不重要 | API count、Timeline gap、NPU Free |
| AI Core Busy 低 | 算子性能差 | batch size、graph 是否生效、scheduler、sampling |
| `LaunchKernelV2` 次数多 | 一定是坏事 | 是否被 graph replay 打包、是否造成 Free |
| Free 很多 | 服务没请求 | Host 是否忙、queue 是否断流、sampling 是否慢 |
| NPU 利用率峰值高 | 系统已优化好 | 平均利用率、P95、Free 占比、TPOT、P99 |

---

# 17. 最终总结

这次 Case01 的核心价值不是“某个参数提升了多少 TPS”，而是建立了一条完整的推理性能分析链路。

对于 Q03：

```text
FULL_DECODE_ONLY
  → PIECEWISE 子图 execute 收敛为 FULL graph replay
  → Host execute/sync 次数下降
  → NPU stream 执行更规整
  → AI Core Busy 提升
  → Decode TPS 提升
```

这是一个强闭合结论。

对于 Q07：

```text
max-num-seqs=128
  → 高并发下扩大 decode batch 上限
  → 命中更大 graph bucket
  → 提高单步计算粒度
  → 提高 NPU 计算密度
  → Decode TPS 大幅提升
```

这是高并发下的主路径结论。

对于 C=8 下 `121746 → 141724` 的额外收益：

```text
现象已被 msprof 证实
但根因仍需进一步验证
```

这是一个值得继续深挖的 runtime / graph / memory 行为问题。

更一般地，本文给出了一套 Ascend LLM 推理性能定位方法：

```text
先看 xperf 判断业务症状
再看 scheduler / graph 日志判断执行路径
再看 CANN API 判断 Host 开销
再看 AI Core Busy 判断 NPU 是否吃饱
再看 Task Duration / Wait 判断算子与空档
最后用 Timeline 定位空洞和同步结构
```

最终目标不是让 Timeline 看起来“颜色更多”或“stream 更多”，而是让系统满足：

```text
更高 Decode TPS
更低 TPOT
可接受的 P99
更高 AI Core Busy
更少无效 Free
更少碎片化 Host execute / sync
```

这才是大模型推理性能优化中真正应该追求的方向。