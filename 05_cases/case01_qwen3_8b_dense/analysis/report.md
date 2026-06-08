# Case01 性能定位报告：Ascend vLLM Graph 与 max-num-seqs 机制剖析

> **作者角色**：推理引擎性能工程师视角  
> **模型**：Qwen3-8B Dense，Atlas 800I A2 / 910B4，TP=1  
> **数据日期**：2026-06-05 ~ 2026-06-06  
> **关联文档**：[`env.md`](../env.md) · [`exp03`](../experiments/exp03_graph_hit_rate.md) · [`exp07`](../experiments/exp07_max_num_seqs.md)

---

## 摘要

在 Qwen3-8B Ascend 推理 Case 中，我们通过 **xperf 压测 → CASE01_PROFILE 运行时日志 → msprof NPU Profile** 三层证据链，闭合了两个核心问题：

1. **Q03**：`compilation-config` + `FULL_DECODE_ONLY` 为何带来约 14% Decode TPS 提升？  
   → 主因是 decode 执行路径从 **PIECEWISE 子图碎片 execute** 切换为 **FULL graph replay**，而非 scheduler 凑出更大 batch。

2. **Q07**：`max-num-seqs` 从 8 增至 128 改变了什么？  
   → **C≥16（已闭合）**：扩大 decode batch 上限 + 命中更大 graph bucket。  
   → **C=8（现象已证实，根因开放）**：scheduler batch 同为 8，但 TPS 99→145；归一化后指向 **replay 频率上升（+89%）+ 单次 replay 设备耗时略降（−16%）**，而非「HBM Read 更高所以更快」；`AI_CORE/token` 几乎不变（+8%），`EventSync/token` 反而更高。

本报告给出完整背景、定位过程、原始数据与工程结论，可作为 Ascend vLLM 性能调优的参考案例。

---

## 1. 问题背景

### 1.1 业务与测试目标

Case01 以 **MindIE vs Ascend vLLM** 在相同硬件、相同模型上的性能差异为主线，目标不是「扫参找最优」，而是 **理解机制、建立可复现的证据链**。

Workload 统一为 xperf **i20-o10**（输入 20 token、输出 10 token），并发覆盖 1～100。四组对照实验：

| test_id | 引擎 | 关键配置 |
|---|---|---|
| `112524` | MindIE | `maxBatchSize=4`（默认 config.json） |
| `113621` | Ascend vLLM | 无 `compilation-config`，`max-num-seqs=8` |
| `121746` | Ascend vLLM | 13 bucket + `FULL_DECODE_ONLY`，`max-num-seqs=8` |
| `141724` | Ascend vLLM | 同 121746，`max-num-seqs=128` |

### 1.2 已观测现象（xperf）

**现象 P3（Q03）**：开启 cudagraph 后 vLLM Decode TPS 全面提升，C=8 时 86.78 → 99.25（+14%），TPOT 0.0641 → 0.0576 s。

**现象 P6（Q02）**：vLLM 原版 NPU 利用率仅 23～30%（手工记录），显著低于 MindIE 的 42～64%。

**现象 P7（Q07）**：`max-num-seqs=128` 后高并发行为剧变——C=8 时 Decode 99.25 → **145.33**（+46%），C=100 时达 **806.80 tokens/s**，远超 MindIE 平台化 ~127 tokens/s。

### 1.3 核心疑问

| ID | 问题 | 初始猜测 |
|---|---|---|
| Q03 | graph bucket 为什么有效？ | bucket 覆盖不足 → eager fallback 多 |
| Q07 | max-num-seqs=128 改变了什么？ | 仅在高并发凑更大 batch |
| Q02 | NPU 利用率为何偏低？ | host launch / sync 开销大 |

这些猜测需要用 **运行时行为** 和 **NPU 侧证据** 验证或推翻。

---

## 2. 定位方法论

我们采用分层证据链，每一层回答不同粒度的问题：

```text
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: xperf          系统吞吐、TPOT、E2E — 「快不快」    │
├─────────────────────────────────────────────────────────────┤
│  Layer 2: CASE01_PROFILE  scheduler / dispatch / aclgraph   │
│                          — 「走了哪条执行路径」              │
├─────────────────────────────────────────────────────────────┤
│  Layer 3: msprof           API / 算子 / Task Wait            │
│                          — 「时间花在哪、NPU 有多忙」        │
└─────────────────────────────────────────────────────────────┘
```

### 2.1 插桩设计（Layer 2）

在 vLLM v1 scheduler、`cudagraph_dispatcher`、Ascend `NPUModelRunner`、`ACLGraphWrapper` 四处加入 `CASE01_PROFILE` 日志（`VLLM_CASE01_PROFILE=1`），记录：

- **scheduler**：每步 `num_scheduled_reqs`、prefill/decode 类型
- **dispatch**：`mode=FULL|PIECEWISE|NONE`，padding bucket
- **aclgraph**：`path=eager|capture|replay`

详见 [`../../../src/README.md`](../../../src/README.md)。

### 2.2 msprof 采集（Layer 3）

三组 vLLM 配置在 **C=8、i20-o10 稳态压测** 期间各采集约 **31s** NPU Profile：

| 目录 | 对应 test_id | 本地路径 |
|---|---|---|
| `113621/` | baseline | `/Users/zhongshangwu/workspace/megvii/qwen35-8b-profile/113621` |
| `121746/` | cudagraph | `.../qwen35-8b-profile/121746` |
| `141724/` | max_seqs=128 | `.../qwen35-8b-profile/141724` |

重点 CSV：

| 文件 | 用途 |
|---|---|
| `api_statistic_*.csv` | Host/CANN API 耗时（graph replay、sync、launch） |
| `op_statistic_*.csv` | 算子类型聚合（MatMul、Attention 总 busy time） |
| `op_summary_*.csv` | 单次算子 Task Duration / **Task Wait Time** |
| `msprof_*.json` | MindStudio Timeline（kernel gap 可视化） |

**Task Wait Time 语义**（摘自 msprof README）：

> Wait = 本 task 开始时间 − 上一 task 开始时间 − 上一 task 耗时

它度量的是 **同一执行流上相邻算子之间的空档**，不是算子内部排队。在 FULL graph 模式下，**步间 scheduler/replay 空档** 会被归因到下一步的第一个算子 wait 上——解读时需结合 API 层与 Duration。

---

## 3. 定位过程

### 3.1 阶段一：推翻「batch 凑不齐」假说（Q03）

**初始假设**：113621 因无 cudagraph bucket，decode 频繁 eager fallback，batch padding 浪费大。

**日志证据**（C=8，100 req）：113621 与 121746 的 scheduler decode batch 分布 **几乎相同**——稳态均为 **96 步 batch=8**。

| `num_scheduled_reqs` | 113621 | 121746 |
|---:|---:|---:|
| 8 | 96 | 96 |
| 7 | 11 | 11 |
| 4 | 8 | 8 |

但 graph dispatch 路径截然不同：

| 配置 | decode dispatch mode | 稳态 batch=8 步数 |
|---|---|---:|
| 113621 | **PIECEWISE ×117**（0 FULL） | 96 |
| 121746 | **FULL ×220**（0 PIECEWISE） | 96 |

**结论 1**：Q03 的收益主因是 **PIECEWISE → FULL_DECODE_ONLY**，不是 batch 形成差异。

### 3.2 阶段二：msprof 闭合 Q03 因果链

| 指标 | 113621 (PIECEWISE) | 121746 (FULL) | 变化 |
|---|---:|---:|---|
| xperf Decode TPS @ C=8 | 86.78 | 99.25 | **+14%** |
| AI_CORE busy time | 7.62s | 9.63s | **+26%** |
| 估算 NPU busy%（AI_CORE/窗口） | 25% | 31% | +6pp |
| MatMul 调用次数 / 31s | 46,922 | 59,564 | **+27%** |
| MatMul 吞吐 (calls/s) | 1,513 | 1,934 | +28% |
| 活跃 Stream 数 | **38** | **2** | 碎片 → 收敛 |
| `aclmdlRIExecuteAsync` | 234ms / **9,611 次** | 10ms / **326 次** | **−96% 调用** |
| `ModelExecute` | 167ms / 9,754 次 | 7ms / 333 次 | **−96% 调用** |
| `StreamSynchronize` | 199ms / 9,754 次 | 26ms / 333 次 | 同步随 execute 次数下降 |

**机制解读**：

- **113621（PIECEWISE）**：每一步 decode 被拆成大量子图，每个子图走 `aclmdlRIExecuteAsync`（9,611 次/31s），对应 38 条 stream 上的碎片 launch。Host 在 **execute + sync** 上消耗大量 wall time，NPU 频繁等待。
- **121746（FULL）**：整步 decode 打成 **一次 graph replay**（326 次/31s，与 decode 步数同量级）。`ModelExecute` 从 9,754 次降至 333 次。NPU 在相同 31s 窗口内多算了 **27% MatMul**，直接转化为 TPS 提升。

MatMul/RIExecute 比值进一步印证：

| 配置 | MatMul 次数 | RIExecute 次数 | 比值 |
|---|---:|---:|---:|
| 113621 | 46,922 | 9,611 | **0.9**（近 1:1，碎片 execute） |
| 121746 | 59,564 | 326 | **33.9**（一次 replay 打包 ~34 个 MatMul） |

**结论 2（Q03 闭合）**：`FULL_DECODE_ONLY` 通过 **消除 piecewise 子图 execute 开销、提高 NPU 有效计算密度** 提升吞吐。H1 **证实**。

### 3.3 阶段三：Q07 的「同 batch 不同 TPS」谜题

**现象**：C=8 时 121746 与 141724 的 scheduler batch 分布相同（均为 96 步 batch=8），但 xperf Decode TPS 相差 **46%**（99.25 vs 145.33）。

**日志确认**：两者均为 `dispatch mode=FULL`，无 PIECEWISE 回退。

| `num_scheduled_reqs` | 121746 | 141724 |
|---:|---:|---:|
| 8 | 96 | 96 |
| `dispatch FULL` | 220 | 229 |

**msprof 对比**（同为 C=8、31s 窗口）——均为 **吞吐结果指标**，只能说明 141724 在相同 wall time 内更忙，**不能单独当根因**（详见 §6.6 归一化分析）：

| 指标 | 121746 | 141724 | 备注 |
|---|---:|---:|---|
| Decode TPS | 99.25 | 145.33 | xperf 实测 |
| AI_CORE busy | 10.1s | 16.0s | 结果指标 |
| replay/s（`ModelExecute`/31s） | 10.8 | **20.5** | 结果指标 |
| MatMul calls/s | 1,934 | 3,321 | 结果指标 |
| Attention hash duration p50 | 33.7µs | **21.3µs** | 待归一化到同 shape 再解读 |
| `EventSynchronize` 总量 | 458ms | 4,282ms | 141724 **per-token sync 更高**（§6.6） |

**结论 3（Q07）**：

- **C≥16 主路径（已闭合）**：`max-num-seqs=8` 时 batch 顶在 8；`max-num-seqs=128` 时可形成 batch=16，命中更大 graph bucket。
- **C=8 额外收益（现象已证实，根因未闭合）**：scheduler batch 同为 8、`dispatch` 均为 FULL，但 TPS +46%。归一化后指向 **replay 频率上升 + 单次 replay 设备耗时略降** 的组合，而非「HBM 更高所以更快」这类因果倒置。详见 §6.6–§6.7。

### 3.4 Attention Task Wait 的误读风险

decode 形态 attention（duration 18～40µs）的 wait 分布：

| 配置 | duration avg | wait p50 | wait p90 |
|---|---:|---:|---:|
| 113621 | 31.7µs | 27.6µs | 79.7µs |
| 121746 | 33.1µs | **597.4µs** | **2,025µs** |
| 141724 | 21.6µs | 2.1µs | 1,028µs |

121746 的 wait p50 远高于 113621，但 **TPS 更高**——这是因为 FULL graph 下 **步间空档被计入下一步 attention 的 wait**，而非 attention kernel 本身变慢（duration 33.1µs vs 31.7µs 几乎相同）。

**工程教训**：msprof 的 Task Wait 不能单独作为「算子慢」指标；必须结合 **Task Duration、API 层 graph execute 次数、AI_CORE busy ratio** 综合判断。

---

## 4. 数据汇总

### 4.1 xperf Decode TPS @ C=8

| 配置 | test_id | Decode TPS | TPOT (s) | vs baseline |
|---|---|---:|---:|---|
| vLLM baseline | 113621 | 86.78 | 0.0641 | — |
| + cudagraph | 121746 | 99.25 | 0.0576 | +14% |
| + max_seqs=128 | 141724 | 145.33 | 0.0367 | +67% |
| MindIE | 112524 | 126.89 | 0.0787 | +46% vs baseline |

### 4.2 msprof 三配置横比（C=8，~31s）

| 维度 | 113621 | 121746 | 141724 |
|---|---:|---:|---:|
| 采集时长 | 31s | 31s | 31s |
| AI_CORE busy | 7.62s (25%) | 9.63s (31%) | 15.46s (50%) |
| MatMul 次数 | 46,922 | 59,564 | 102,165 |
| Attention 次数 | 11,581 | 14,789 | 25,367 |
| Stream 数 | 38 | 2 | 2 |
| RIExecute 次数 | 9,611 | 326 | 624 |
| ModelExecute 次数 | 9,754 | 333 | 630 |

### 4.3 CANN API 关键项（Time / Count）

| API | 113621 | 121746 | 141724 |
|---|---:|---:|---:|
| `aclmdlRIExecuteAsync` | 234ms / 9611 | 10ms / 326 | 17ms / 624 |
| `ModelExecute` | 167ms / 9754 | 7ms / 333 | 12ms / 630 |
| `aclmdlRICaptureGetInfo` | 91ms / 42068 | 14ms / 5980 | 16ms / 6242 |
| `EventSynchronize` | 241ms / 700 | 458ms / 888 | 4282ms / 1540 |
| `StreamSynchronize` | 199ms / 9754 | 26ms / 333 | 2622ms / 630 |
| `LaunchKernelV2` | 565ms / 73545 | 555ms / 57427 | 825ms / 67956 |

---

## 5. 结论与建议

### 5.1 已闭合结论

| 问题 | 结论 | 证据等级 |
|---|---|---|
| **Q03** | `FULL_DECODE_ONLY` 将 decode 从 PIECEWISE 切到 FULL replay，降低 host execute/sync，提高 NPU 计算密度 | **强证实**（log + msprof） |
| **Q07（C≥16）** | `max-num-seqs` 决定 scheduler decode batch 上限与 graph bucket 可达范围 | **强证实**（log） |
| **Q07（C=8）** | 同 batch 下 TPS 更高已证实；根因未闭合（归一化见 §6.6） | **现象证实 / 根因开放** |
| **H1** | Graph 执行路径是 Q03 主因 | **证实** |
| **H5** | max-num-seqs 扩大改变调度行为 | **部分证实**（C=16 强，C=8 副效应待深挖） |

### 5.2 仍开放问题

| 问题 | 缺口 | 建议动作 |
|---|---|---|
| **Q01** MindIE kernel 优势 | 无 MindIE msprof | 同 workload 采 MindIE profile |
| **Q02** NPU idle 根因 | 无 timeline 可视化 | MindStudio 看 113621 kernel gap |
| **Q04** 竞争格局 | 桌面分析完成（exp04）；C=1～4 仍输 MindIE，C≥6 141724 反超 | MindIE msprof C=1 |
| **Q05/Q06** MindIE 平台化 | xperf 归纳完成（exp05）；机制待 batch 日志 | MindIE msprof C=8 + scheduler 日志 |

### 5.3 工程建议

1. **生产默认开启 `FULL_DECODE_ONLY`**：Q03 证据充分，收益稳定（+14% @ C=8），且随并发放大。
2. **`max-num-seqs` 按 SLA 与显存设置**：C≥16 时决定 batch 上限（已证实）；C=8 下额外收益存在但根因未闭合，不宜过度解读为「单 token 必然更省」。
3. **Profile 读数规范**：对比配置时固定 workload（i20-o10）、固定并发（C=8）、固定窗口（≥30s）；**Task Wait 不可单独下结论**。
4. **后续优化方向**：113621 的 38 stream 碎片路径是 Q02（低 NPU util）的直接线索；MindIE 42～64% vs vLLM 25～50% 的差距，需在 MindIE msprof 上对比 attention/matmul 占比。

---

## 6. 深挖指南：121746 → 141724 @ C=8（现象已证实，根因未完全闭合）

> **立场**：xperf + scheduler log + msprof 已证实「同 batch、更高 TPS」；本节说明 **哪些能从本地 msprof 继续挖**，哪些 **必须补 CASE01 日志或重采**。

### 6.1 能力矩阵：本地 msprof 能回答什么

| 深挖项 | 本地 msprof 可否 | 用哪些文件 | 当前结论 |
|---|---|---|---|
| Timeline 稳态对齐 | **部分可以** | `op_summary` 时间戳、`msprof.json` | 按 MatMul 累计曲线对齐，141724 全程领先约 **1.7×**（见 §6.2） |
| graph bucket hit | **不可以** | — | 需 `CASE01_PROFILE` `event=dispatch` |
| graph capture / replay | **部分可以** | `api_statistic` | `RIExecute` 326→624 次/31s；`TaskUpdate` 11.7k→22.4k |
| workspace / 内存布局 | **不可以** | — | msprof 无 allocator 语义；`npu_mem` 仅 HBM 占用 |
| HBM / LLC | **可以** | `hbm.csv`、`llc_read_write.csv` | HBM 读 +69%；LLC hit 相近（§6.3） |
| Attention kernel 路径 | **部分可以** | `op_summary` Op Name | **同一编译 hash**；duration 33.7→21.3µs（§6.4） |
| scheduler / sampling 时间 | **不可以** | — | 需 `event=scheduler` 与 host trace |
| request 生命周期 | **不可以** | — | 需 xperf per-request 或应用日志 |

### 6.2 本地 msprof 已挖出的新证据（121746 vs 141724）

**（1）稳态吞吐曲线：141724 全程更高，但波动更大**

对 `op_summary` 中 MatMul 做 1s 分桶（取中间 70% 窗口）：

| 配置 | MatMul/s 均值 | min | max | pstdev |
|---|---:|---:|---:|---:|
| 121746 | 1,895 | 1,366 | 2,131 | 173 |
| 141724 | **3,406** | 1,192 | **4,350** | **811** |

141724 平均约 **1.8×**，但方差大——时间线里可能有 **capture / sync 低谷** 与 **稳态高峰** 交替，宜在 MindStudio 标出低谷对应 API（`EventSynchronize` / `StreamSynchronize`）。

**（2）Graph replay 频率与 xperf 一致**

| 配置 | `RIExecute`/31s | 估算 replay/s | xperf decode 步/s（TPS/8） |
|---|---:|---:|---:|
| 121746 | 326 | 10.5 | 12.4 |
| 141724 | 624 | **20.1** | **18.2** |

同 batch 下 141724 **每秒图回放次数约 2×**，与 MatMul 增量同向。

**（3）HBM / LLC：内存带宽形态不同，占用几乎相同**

| 配置 | HBM Read (MB/s) | HBM Write (MB/s) | LLC Hit (%) | LLC Throughput |
|---|---:|---:|---:|---:|
| 121746 | 49,270 | 646 | 40.9 | 2,753 MB/s |
| 141724 | **83,095** | **340** | 38.4 | 3,042 MB/s |

`npu_mem` HBM 占用：121746 **26,186 MB** vs 141724 **26,208 MB**（差 <0.1%）→ **不是**「多占显存换性能」，而是 **访存模式** 不同（读带宽更高、写更少）。

**（4）Attention：同一 kernel hash，运行耗时差 37%**

主路径算子均为同一编译名：

`FusedInferAttentionScore_8cd36e66e4ceb2d60ef96db29a147347_5000000000010200103`

| 配置 | 调用次数 | duration p50 | Block Dim |
|---|---:|---:|---|
| 121746 | 12,125 | **33.7µs** | 0 |
| 141724 | 22,847 | **21.3µs** | 0 |

- **不是**换了另一套 attention 算子实现（hash 相同）。
- **是**同一 kernel 在 141724 下 **单次执行更快**；可能原因包括：graph 打包方式不同、KV / padding 形态不同、步间 pipeline 重叠不同——**msprof  alone 无法定性是哪一个**。

duration 分布也发生 **整体左移**：

| 配置 | `<25µs` | `25–35µs` | `35–45µs` |
|---|---:|---:|---:|
| 121746 | 961 | **10,034** | 3,763 |
| 141724 | **24,548** | 819 | — |

**（5）Host 侧：141724 sync 更重，但 NPU 算得更多**

| API | 121746 | 141724 |
|---|---:|---:|
| `EventSynchronize` | 458ms | **4,282ms** |
| `StreamSynchronize` | 26ms | **2,622ms** |
| `aclrtMemcpyAsync` | 48ms | **110ms** |
| `MemcpyAsync` | 16ms | **41ms** |

净效果：host 等待增加，但 **NPU AI_CORE busy +60%** → 系统 TPS 仍升。**不能**把 141724 的 sync 当成纯负面；需在 Timeline 上看 sync 是否与 NPU 计算重叠。

### 6.3 推荐深挖路径（按性价比）

```text
Phase A — 仅用本地 msprof（今天可做）
  1. MindStudio 打开 121746 / 141724 的 msprof.json
  2. 框选中间 15s steady-state decode，对比 NPU 占用条带密度
  3. 在同一窗口统计 EventSynchronize 与 AI_CORE 是否重叠
  4. 对 op_summary 导出脚本：MatMul/s 分桶 + attention duration CDF

Phase B — 补 CASE01 日志（闭合 bucket / scheduler）
  5. 141724 vs 121746 同脚本重跑，grep dispatch padded_tokens / full_hit
  6. 对比 cudagraph_keys_init 捕获了哪些 bucket

Phase C — 闭合根因（需源码或 CANN 工具）
  7. workspace 分配：torch-npu / vLLM allocator 日志
  8. 141724 是否因 max-num-seqs=128 走了不同 graph capture 初始化路径（读 aclgraph.py）
```

### 6.4 本地分析脚本示例（`op_summary` 分桶）

```bash
# 在 qwen35-8b-profile 目录执行；输出 MatMul/s 与 attention duration 分位
python3 - <<'PY'
import csv, statistics
from pathlib import Path
from collections import defaultdict

def analyze(cfg):
    op = sorted(Path(cfg, "mindstudio_profiler_output").glob("op_summary_*.csv"))[0]
    mm_t, attn_d = [], []
    with open(op) as f:
        for r in csv.DictReader(f):
            t = float(r["Task Start Time(us)"])
            if "MatMul" in r["OP Type"]:
                mm_t.append(t)
            if "FusedInferAttentionScore" in r["OP Type"]:
                attn_d.append(float(r["Task Duration(us)"]))
    mm_t.sort()
    t0, t1 = mm_t[int(len(mm_t)*0.15)], mm_t[int(len(mm_t)*0.85)]
    bins = defaultdict(int)
    for t in mm_t:
        if t0 <= t <= t1:
            bins[int((t-t0)/1e6)] += 1
    vals = [bins[i] for i in sorted(bins)]
    attn_d.sort()
    print(cfg, "matmul/s", round(statistics.mean(vals)), "attn p50 us", round(attn_d[len(attn_d)//2], 1))

for c in ("121746", "141724"):
    analyze(f"/Users/zhongshangwu/workspace/megvii/qwen35-8b-profile/{c}")
PY
```

### 6.5 归一化分析（本地 msprof 可算，2026-06-06）

> **核心原则**：`AI Core Busy 更高`、`HBM Read 更高`、`MatMul/s 更高` 是 **高吞吐的伴随结果**，不一定是原因。  
> 必须改问：141724 为何在同样 C=8、batch=8、FULL graph 下，**每秒 decode step / output token 更多**？

#### 6.5.1 三组指标框架

| 指标组 | 回答的问题 | 能否解释根因 |
|---|---|---|
| **每 31s 总量**（§4.2） | 谁更忙？ | 否，仅为结果 |
| **每 output token**（下表） | 单 token 成本是否变化？ | 部分 |
| **每 graph replay**（下表） | 单次 replay 是否更高效？ | 部分 |

**output token 估算**：`TPS × 31s` → 121746 **3,057** / 141724 **4,471**（±profile 含 prefill/warmup 误差，精确值待 xperf 窗口对齐）。

#### 6.5.2 归一化对比表

| 指标 | 121746 | 141724 | 比值 | 解读 |
|---|---:|---:|---:|---|
| **replay/s** | 10.8 | 20.5 | **1.89×** | 主差异：每秒 replay 更多 |
| **平均 replay 间隔** | 92.5ms | 48.8ms | **0.53×** | step 间节奏更快 |
| 隐含 TPS（replay/s×8） | 86.5 | 163.8 | 1.89× | 与 xperf 99/145 量级一致† |
| **AI_CORE busy / token** | 3.31ms | 3.58ms | 1.08× | 单 token 设备计算 **几乎不变** |
| **AI_CORE busy / replay** | 30.4ms | **25.4ms** | **0.84×** | 单次 replay 设备耗时 **更低** |
| MatMul calls / token | 19.48 | 22.85 | 1.17× | 略升，需 shape 过滤确认 |
| MatMul calls / replay | 178.9 | 162.2 | 0.91× | 单次 replay 算子数略少 |
| HBM Read / token（估） | 496 MB | 572 MB | 1.15× | 单 token 访存 **未下降** |
| HBM Read / replay（估） | 4.46 GB | 4.06 GB | 0.89× | 单次 replay 访存略低 |
| **EventSync / token** | 0.15ms | **0.96ms** | **6.4×** | 141724 单 token sync **更重** |
| **StreamSync / token** | 0.009ms | **0.59ms** | **68×** | 同上 |
| Attention hash duration p50 | 33.7µs | **21.3µs** | 0.63× | 同 hash kernel **更快**（待 shape 确认） |
| 中间 10s MatMul/s | 1,934 | 3,844 | 1.99× | 稳态窗口结论同向 |

†141724 隐含 TPS 高于 xperf，说明 profile 窗口内 steady decode 占比或 phase 与 xperf 全窗口不完全一致（**H3：窗口不可比** 待排除）。

#### 6.5.3 问题 A vs 问题 B 的判断

```text
Decode TPS ≈ 1 / 每 token wall time
每 token wall time ≈ device_compute + memory + host_gap + replay_overhead + sync + sampling
```

| 假设 | 预期信号 | 本地 msprof 是否符合 |
|---|---|---|
| **A：单 token 计算更省** | AI_CORE/token↓，duration↓，HBM/token↓ | **弱**：AI_CORE/token 仅 +8%；HBM/token +15%；但 **attention p50 −37%** |
| **B：step 间 gap 更少** | replay/s↑，replay 间隔↓，duration 相近 | **强**：replay/s **1.89×**，间隔 **92→49ms** |
| **A+B 组合** | 两者兼有 | **最可能**：replay 间隔减半 + 单次 replay AI_CORE **−16%** + attention 更快 |

**重要反证**：141724 的 **EventSync/token、StreamSync/token 显著更高**——收益 **不是**「sync 更少」，而是 **尽管 sync 更重，replay 更密、单次 replay 更快**，净 TPS 仍升。

#### 6.5.4 分解公式（当前最佳理解）

```text
TPS 提升 (+46%) ≈ replay 频率提升 (+89%) × 单次 replay 效率提升 (~16%)
                  − host/sync 等非重叠开销（per-token sync 更高）
                  ± profile 窗口 phase 误差
```

**不能写**：「HBM Read 更高所以性能更好。」  
**应写**：「HBM Read 更高因为 31s 内完成了更多 decode 计算；归一化到 per-replay 后 HBM 反而略低。」

### 6.6 待验证假设树（121746 → 141724 @ C=8）

| ID | 假设 | 支持信号 | 状态 |
|---|---|---|---|
| **H7.1** | 单位 token 计算效率提升 | attention p50↓；AI_CORE/replay↓ | **部分支持**（AI_CORE/token 几乎不变） |
| **H7.2** | step 间 gap 减少 | replay/s↑；replay 间隔↓ | **强支持** |
| **H7.3** | profile 窗口不可比 | 隐含 TPS vs xperf 偏差；前 10s warmup | **待排除** |
| **H7.4** | max-num-seqs 改变 runtime 布局 | TaskUpdate 2×；sync/token 6× | **待验证**（需 graph capture 日志） |

### 6.7 还需你提供什么（闭合根因的最小集合）

| 优先级 | 需要的信息 | 用途 |
|---|---|---|
| **P0** | 两次 profile **相对 xperf 的起止时间**（是否在稳态 C=8 中段） | 排除 H7.3 |
| **P0** | profile 窗口内 **实际 output token 数**（xperf individual 或引擎 counter） | 精确 per-token 分母 |
| **P1** | 141724 vs 121746 的 **CASE01 `event=dispatch`** 日志（C=8 同脚本） | bucket=8 的 padded_tokens / full_hit |
| **P1** | MindStudio **Overlap Free 占比**（中间 10s 截图或导出） | 验证 gap 假设 |
| **P2** | `ModelExecute` **逐次时间戳**（host `api_event` 或 msprof 事件层） | replay gap p50/p90 分布 |
| **P2** | 点选 MatMul/Attention 的 **Input Shapes**（两配置各 5 条） | 确认同 shape 下 duration 对比成立 |

**不需要重采整个 msprof** 即可推进：P0+P1 用现有 xperf 导出 + 补一轮 CASE01 日志即可。

### 6.8 当前应坚持的结论

| 层级 | 状态 |
|---|---|
| **现象** | C=8 同 batch，141724 TPS +46% — **已证实** |
| **结果指标** | 141724 在 31s 内 AI_CORE busy、HBM Read、MatMul/s 更高 — **已证实** |
| **归一化线索** | replay/s +89%；replay 间隔 −47%；AI_CORE/replay −16%；AI_CORE/token 仅 +8% — **本地 msprof 已算** |
| **根因** | 为何 max-num-seqs=128 改变 replay 节奏与 attention duration — **未闭合** |

---

## 7. 附录

### A. 推荐阅读顺序（实操）

```text
1. api_statistic  →  host 瓶颈？ graph replay？ sync？
2. op_statistic   →  NPU 总计算量（MatMul/Attention busy）
3. op_summary     →  单算子 duration vs wait（注意语义）
4. msprof.json    →  MindStudio Timeline 看 steady-state decode gap
```

### B. 证据文件索引

| 类型 | 路径 |
|---|---|
| xperf 原始 | [`results/xperf-results/`](../results/xperf-results/) |
| CASE01 log 说明 | [`exp03 §4`](../experiments/exp03_graph_hit_rate.md)、[`exp07 §4`](../experiments/exp07_max_num_seqs.md) |
| msprof 原始 | `qwen35-8b-profile/{113621,121746,141724}/`（见 §2.2） |
| 假设树 | [`hypothesis.md`](hypothesis.md) |
| 源码插桩 | [`../../../src/README.md`](../../../src/README.md) |

### C. 修订历史

| 日期 | 内容 |
|---|---|
| 2026-06-05 | CASE01_PROFILE 日志闭合 Q03/Q07 scheduler 路径 |
| 2026-06-06 | msprof 三组 C=8 数据入库，闭合 Q03，补充 Q07 C=8 副效应 |
| 2026-06-06 | §6 深挖指南：本地 msprof 能力矩阵 + 121746/141724 二次分析 |
| 2026-06-06 | §6.5–§6.8：per-token / per-replay 归一化；根因改标「开放」 |
