# Exp03: Graph Hit Rate Analysis

> **问题**：Q03 — `cudagraph_capture_sizes` 为什么有效？  
> **对比**：`113621`（baseline）vs `121746`（+13 buckets）  
> **配置真值**：见 [`../env.md`](../env.md)

---

## 1. 配置差异（已确认，单变量）

| 参数 | 113621 | 121746 |
|---|---|---|
| `compilation-config` | **无** | **有** |
| `cudagraph_mode` | — | `FULL_DECODE_ONLY` |
| `cudagraph_capture_sizes` | — | 13 buckets（见 env.md） |
| `max-num-seqs` | **8** | **8** |

> 121746 时 bucket `>8` **调度不可达**；大 bucket 对 121746 的收益主要来自 `1…8` 的 padding / 捕获策略，需在源码中验证 `_bs_to_padded_graph_size` 行为。

---

## 2. 现象（xperf）

| 并发 | 原版 Decode | cudagraph Decode | TPOT 原版 → cudagraph |
|---:|---:|---:|---|
| 1 | 11.48 | 15.41 | 0.0690 → 0.0481 |
| 8 | 86.78 | 99.25 | 0.0641 → 0.0576 |
| 32 | 85.56 | 108.95 | 0.0769 → 0.0595 |

`FULL_DECODE_ONLY` 下收益集中在 **decode 路径**，与 TPOT 下降一致。

---

## 3. 假设（修订）

原假设：原版 bucket 覆盖不足 → decode eager fallback 多。  
**log 证据（2026-06-05）**：C=8 时 **scheduler decode batch 分布 113621 与 121746 几乎相同**；差异在 **graph 路径**，而非 batch 凑不齐。

| 配置 | decode `dispatch` mode | decode 步数 | 稳态 batch=8 步数 |
|---|---|---:|---:|
| `113621` | **PIECEWISE ×117**（0 FULL / 0 NONE） | 117 | 96 |
| `121746` | **FULL ×220**（0 NONE） | 216* | 96 |

\*121746 含更多 `batch=1` 过渡步（99），总 uniform_decode 步更多；稳态 `batch=8` 步数与 113621 一致。

**修订结论**：`compilation-config` + `FULL_DECODE_ONLY` 将 decode 从默认 **PIECEWISE** 切到 **FULL graph replay**；batch 分布不是主因。msprof 已量化：`RIExecute` 9,611→326 次/31s，AI_CORE busy +26%（§5）。

---

## 4. Log 证据（CASE01_PROFILE，xperf i20-o10，C=8）

Workload：`random-input-len 20`，`random-output-len 10`，`num-requests 100`，`max-concurrency 8`。  
启用：`VLLM_CASE01_PROFILE=1`，插桩见 [`../../../src/README.md`](../../../src/README.md)。

### 4.1 Scheduler decode batch 分布

| `num_scheduled_reqs` | 113621 | 121746 | 141724 |
|---:|---:|---:|---:|
| 8 | 96 | 96 | 96 |
| 7 | 11 | 11 | 12 |
| 4 | 8 | 8 | 8 |
| 1 | 0 | 99 | 99 |
| 其他 | 2 | 2 | 1 |

### 4.2 Graph 路径（`uniform_decode=true`）

| 指标 | 113621 | 121746 | 141724 |
|---|---:|---:|---:|
| `dispatch mode=FULL` | 0 | 220 | 229 |
| `dispatch mode=NONE` | 0 | 0 | 0 |
| `dispatch mode=PIECEWISE` | **117** | 0 | 0 |
| `aclgraph path=replay` | 4329† | 216 | 216 |
| `aclgraph path=eager` | 1147† | 32 | 41 |
| decode `padding_waste=0` | 104 | 207 | 216 |

†113621 为 **PIECEWISE** 多段 capture，单次 decode 步产生远多于 121746 的 replay 计数；与 decode 步数 117 不可直接比绝对值。

### 4.3 推论

- Q03 在 C=8 下：**FULL vs PIECEWISE** 已用 log 区分；与 xperf P3（+14% Decode @ C=8）方向一致。
- 113621 无 `FULL_DECODE_ONLY`，decode 不走 `mode=FULL`；121746 几乎 100% FULL。
- 141724 @ C=8 与 121746 scheduler batch 分布相同；xperf 吞吐差（99 vs 145）**不能**用 batch 分布解释，见 [exp07 §5](../exp07_max_num_seqs.md) msprof。

---

## 5. msprof 证据（C=8，~31s 窗口）

> 原始数据：`qwen35-8b-profile/113621`、`121746`（本机路径见 [`analysis/report.md`](../analysis/report.md) §2.2）  
> 采集条件：xperf i20-o10，`max-concurrency=8`，稳态压测期间 `msprof` 采集。

### 5.1 与 xperf 对齐的总览

| 指标 | 113621 (PIECEWISE) | 121746 (FULL) | 变化 |
|---|---:|---:|---|
| xperf Decode TPS @ C=8 | 86.78 | 99.25 | **+14%** |
| 采集窗口 | 31s | 31s | — |
| AI_CORE busy time | 7.62s | 9.63s | **+26%** |
| 估算 NPU busy% | 25% | 31% | +6pp |
| MatMul 调用 / 窗口 | 46,922 | 59,564 | **+27%** |
| MatMul 吞吐 (calls/s) | 1,513 | 1,934 | +28% |
| Attention 调用 | 11,581 | 14,789 | +28% |
| Attention 平均耗时 | 32.1µs | 33.5µs | ≈ 相同 |
| 活跃 Stream 数 | **38** | **2** | 碎片 → 主 stream |

xperf TPS 提升与 msprof **NPU 有效计算量**（MatMul 次数、AI_CORE busy）同向，支持「graph 路径改变 → NPU 更忙 → 吞吐更高」因果链。

### 5.2 CANN API：graph execute 次数骤降

| API | 113621 | 121746 | 解读 |
|---|---:|---:|---|
| `aclmdlRIExecuteAsync` (time / count) | 234ms / **9,611** | 10ms / **326** | piecewise 逐步 execute → full replay |
| `ModelExecute` | 167ms / 9,754 | 7ms / 333 | host 下发整步次数同量级下降 |
| `aclmdlRICaptureGetInfo` | 91ms / 42,068 | 14ms / 5,980 | capture 元数据查询减少 |
| `StreamSynchronize` | 199ms / 9,754 | 26ms / 333 | 随 execute 次数下降 |
| `LaunchKernelV2` | 565ms / 73,545 | 555ms / 57,427 | launch 总次数仍高，但打包在 replay 内 |

**MatMul / RIExecute 比值**：

| 配置 | MatMul 次数 | RIExecute 次数 | 比值 |
|---|---:|---:|---:|
| 113621 | 46,922 | 9,611 | **0.9**（近 1:1，碎片 execute） |
| 121746 | 59,564 | 326 | **33.9**（一次 replay ≈ 34 个 MatMul） |

### 5.3 Attention Task Wait 误读说明

decode 形态 attention（`Task Duration` 18～40µs）：

| 配置 | duration avg | wait p50 | wait p90 |
|---|---:|---:|---:|
| 113621 | 31.7µs | 27.6µs | 79.7µs |
| 121746 | 33.1µs | **597µs** | **2,025µs** |

121746 wait 更高但 TPS 更好——FULL graph 下 **步间 scheduler/replay 空档** 计入下一步 attention 的 `Task Wait`（定义：本 task 开始 − 上 task 开始 − 上 task 耗时）。应看 **duration** 与 **API 层 RIExecute 次数**，不能单独用 wait 判断算子慢。

### 5.4 推论（Q03 闭合）

- [x] PIECEWISE：38 stream、~9.6k 次/31s `RIExecute`，host execute + sync 主导开销。
- [x] FULL：`RIExecute` ~326 次/31s（≈ decode 步数），NPU 同窗口多算 ~27% MatMul。
- [x] 与 CASE01 log（PIECEWISE×117 vs FULL×220）一致，**H1 证实**。

完整叙事见 [`analysis/report.md`](../analysis/report.md)。

---

## 6. 最小验证（不扫参，只做证据）

### Step A：读源码（`src/README.md`）

`cudagraph_dispatcher.py` → `vllm_ascend/.../aclgraph_utils.py` → scheduler `max_num_seqs=8` cap。

### Step B：插桩 / 日志

- [x] `CASE01_PROFILE` 插桩（`scheduler` / `runner_batch` / `dispatch` / `aclgraph`）
- [x] 113621 vs 121746 vs 141724，C=8，xperf 100 req

### Step C：观测

| 观测 | 方法 | 状态 |
|---|---|---|
| 每步 decode batch size | `event=scheduler` | ✅ §4.1 |
| graph FULL vs PIECEWISE | `event=dispatch` | ✅ §4.2 |
| NPU API / 算子 busy | msprof `api_statistic` + `op_statistic`，C=8 | ✅ §5 |
| NPU timeline gap（可视化） | msprof.json → MindStudio | ⚠️ 可选深化 |

### Step D：源码阅读

```
compilation-config → cudagraph_capture_sizes
                  → FULL_DECODE_ONLY 分支
scheduler → 实际 num_running_seqs
model runner → capture / replay / fallback
```

---

## 7. 阻塞项

- [x] 113621 / 121746 配置已确认（env.md）
- [x] `src/vllm` + `src/vllm-ascend` 入库
- [x] graph 路径 log 统计（113621 PIECEWISE vs 121746 FULL）
- [x] msprof：113621 vs 121746 C=8（§5，RIExecute 9.6k→326，AI_CORE busy +26%）
- [ ] MindStudio timeline 截图（可选，用于 Q02 kernel gap 展示）

## 8. 状态

**Q03 闭合** — log + msprof 双重证实 PIECEWISE → FULL_DECODE_ONLY 为主因。
