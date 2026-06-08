# Exp07: max-num-seqs 8 → 128

> **问题**：Q07 — `max-num-seqs` 改变了什么？  
> **对比**：`121746`（cudagraph + max-num-seqs=**8**）vs `141724`（cudagraph + max-num-seqs=**128**）  
> **配置真值**：[`../env.md`](../env.md)

---

## 1. 受控变量

| 参数 | 121746 | 141724 |
|---|---|---|
| `compilation-config` | 相同（13 buckets, FULL_DECODE_ONLY） | 相同 |
| `max-num-seqs` | **8** | **128** |

**关键推论**：121746 的 cudagraph bucket 中 `16, 32, …, 128` 在调度上**不可达**；141724 才启用大 bucket。

---

## 2. 现象（xperf，节选）

| 并发 | 121746 Decode | 141724 Decode | MindIE Decode |
|---:|---:|---:|---:|
| 8 | 99.25 | 145.33 | 126.89 |
| 16 | — | 295.69 | 127.01 |
| 100 | 108.63 | 806.80 | 123.85 |

141724 高并发系统吞吐远超 MindIE，但 E2E 在 C=100 仍优于 MindIE（1.16 vs 5.89 s）— 需区分 **系统吞吐** vs **单请求延迟**。

---

## 3. 假设

`max-num-seqs` 提高 → scheduler 每步可合并更多 decode 请求 → 实际 batch size 上升 → 更大 graph bucket 命中 + 更高 NPU 利用率 → Decode TPS 非线性上升。

与 Q03 正交：Q03 在 batch≤8 内优化单步 decode；Q07 改变 batch 规模上限。

---

## 4. Log 证据（CASE01_PROFILE，xperf i20-o10）

### 4.1 C=8：121746 vs 141724（batch 无差，符合预期）

| `num_scheduled_reqs` | 121746 | 141724 |
|---:|---:|---:|
| 8 | 96 | 96 |
| 7 | 11 | 12 |
| 1 | 99 | 99 |
| `dispatch FULL`（decode） | 220 | 229 |

C=8 时 `max-num-seqs` 8 vs 128 **不改变** decode batch 分布；xperf 吞吐差（99 vs 145）**现象已证实、根因未闭合**（§5.4 归一化分析），非 batch 分布。

### 4.2 C=16：121746 batch 顶在 8，141724 出现 batch=16

| `num_scheduled_reqs` | 121746 | 141724 |
|---:|---:|---:|
| **16** | **0** | **47** |
| 8 | 96 | 96 |
| 15 | 0 | 7 |
| `dispatch FULL`（decode） | 121 | 295 |
| `padded_tokens=16` + `full_hit` | 无 | 有（`num_reqs=16` replay） |

**121746 C=16**（`max-num-seqs=8`）：decode batch **从未超过 8**（96 步 batch=8，无 batch=16）。  
**141724 C=16**（`max-num-seqs=128`）：**47 步 batch=16**，`padded_tokens=16`、`path=replay` 命中 16 档 FULL graph。

### 4.3 推论

- **H5 / Q07 核心机制已证实**：`max-num-seqs` 决定 scheduler + graph bucket 可达上限；C=16 时仅 141724 形成 batch=16。
- 与 xperf P7 一致：141724 C=16 Decode **295.69** vs 121746 在 C=8 仅 ~99（121746 C=16 无 xperf 点，但 log 说明其无法凑 16-batch）。
- msprof C=8（§5）：141724 在 31s 内更忙（结果指标）；归一化后见 §5.4。

---

## 5. msprof 证据

### 5.1 C=8：121746 vs 141724（同 batch，不同 TPS）

> 原始数据：`qwen35-8b-profile/121746`、`141724`  
> 采集：~31s，xperf i20-o10，C=8。

| 指标 | 121746 | 141724 | 变化 |
|---|---:|---:|---|
| xperf Decode TPS @ C=8 | 99.25 | 145.33 | **+46%** |
| scheduler batch=8 步数 | 96 | 96 | **相同** |
| AI_CORE busy / 窗口 | 9.63s (31%) | 15.46s (**50%**) | +60% |
| MatMul 调用 / 31s | 59,564 | 102,165 | **+72%** |
| MatMul 吞吐 (calls/s) | 1,934 | 3,321 | +72% |
| Attention 调用 | 14,789 | 25,367 | +71% |
| Attention 平均耗时 | 33.5µs | **21.6µs** | −35% |
| `aclmdlRIExecuteAsync` | 10ms / 326 | 17ms / 624 | 调用 +91% |
| `EventSynchronize` | 458ms | **4,282ms** | host sync 更重 |
| `StreamSynchronize` | 26ms | **2,622ms** | 同上 |
| `RICaptureTaskUpdate*` | ~11.7k 次 | **~22.4k 次** | 图更新更频繁 |

**推论（仅描述现象，非根因）**：

- C=8 时 batch 分布相同（§4.1），TPS 差 **不能** 归因于 scheduler 凑批。
- 141724 在相同 31s 内 **NPU 算了更多**（MatMul +72%、AI_CORE busy +60%）——这些是 **高吞吐的伴随结果**，不是因果解释。
- 根因判断须用 §5.4 归一化指标；当前 **未闭合**。

**本地 msprof 补充观察（2026-06-06）**：

| 发现 | 121746 | 141724 | 含义 |
|---|---:|---:|---|
| 同一 attention kernel hash | ✓ | ✓ | 非换算子，是 **同 kernel 更快**（p50 33.7→21.3µs） |
| HBM 占用 | 26,186 MB | 26,208 MB | 非显存多占 |
| HBM Read / Write | 49 / 0.6 GB/s | **83 / 0.3 GB/s** | 读带宽更高、写更少 |
| `RIExecute`/31s | 326 | 624 | replay 频率 ~2× |
| MatMul/s（稳态 1s 分桶） | 1,895 | 3,406 | 与 TPS 差同向 |

### 5.4 归一化分析（121746 vs 141724 @ C=8）

> **原则**：`AI Core Busy 更高`、`HBM Read 更高`、`MatMul/s 更高` 是结果，不一定是原因。  
> 完整论述见 [`analysis/report.md`](../analysis/report.md) §6.5–§6.8。

**output token 估算**（分母）：`TPS × 31s` → 121746 **3,057** / 141724 **4,471**（待 xperf 窗口精确值替换）。

#### 每 output token

| 指标 | 121746 | 141724 | 比值 | 解读 |
|---|---:|---:|---:|---|
| AI_CORE busy / token | 3.31 ms | 3.58 ms | 1.08× | 单 token 设备成本 **几乎不变** |
| HBM Read / token（估） | 496 MB | 572 MB | 1.15× | 单 token 访存 **未下降** |
| EventSync / token | 0.15 ms | 0.96 ms | **6.4×** | 141724 per-token sync **更重** |
| StreamSync / token | 0.009 ms | 0.59 ms | **68×** | 同上 |

→ **问题 A（单 token 更省）**：弱支持。收益 **不是**「sync 更少」。

#### 每 graph replay（`ModelExecute`）

| 指标 | 121746 | 141724 | 比值 | 解读 |
|---|---:|---:|---:|---|
| replay/s | 10.8 | 20.5 | **1.89×** | 每秒 replay 更多 |
| 平均 replay 间隔 | 92.5 ms | 48.8 ms | 0.53× | step 节奏更快 |
| AI_CORE busy / replay | 30.4 ms | 25.4 ms | **0.84×** | 单次 replay **更省 16%** |
| MatMul / replay | 178.9 | 162.2 | 0.91× | 单次 replay 算子略少 |
| HBM Read / replay（估） | 4.46 GB | 4.06 GB | 0.89× | 单次 replay 访存略低 |

→ **问题 B（gap 更少）**：强支持（replay 频率 +89%，间隔减半）。

#### Kernel（同 attention hash）

| 配置 | duration p50 | 备注 |
|---|---:|---|
| 121746 | 33.7µs | hash 相同 |
| 141724 | 21.3µs | 同 kernel 更快，待 Input Shape 确认 |

#### 当前最佳理解

```text
TPS +46% ≈ replay 更密 (+89%) × 单次 replay 略快 (~16%) − 更高的 per-token sync
```

**不能写**：「HBM Read 更高所以更快。」  
**应写**：「HBM Read 更高因为 31s 内完成了更多 decode；归一化到 per-replay 后 HBM 反而略低。」

#### 待验证假设（H7.x）

| ID | 假设 | 状态 |
|---|---|---|
| H7.1 | 单 token 计算效率提升 | 弱（AI_CORE/token +8%） |
| H7.2 | step 间 gap 减少 | **强**（replay/s +89%） |
| H7.3 | profile 窗口不可比 | 待排除（隐含 TPS 163 vs xperf 145） |
| H7.4 | max-num-seqs 改变 runtime 布局 | 待验证（需 dispatch 日志） |

decode 形态 attention wait（duration 18～40µs）：

| 配置 | wait p50 | wait p90 | 备注 |
|---|---:|---:|---|
| 121746 | 597µs | 2,025µs | FULL graph 步间空档计入 wait |
| 141724 | **2.1µs** | 1,028µs | 步内快、尾部仍有长 wait |

### 5.2 C=16（log 已闭合，msprof 待采）

C=16 时 141724 出现 47 步 batch=16、`padded_tokens=16` FULL replay——此为 Q07 **主路径**。建议补采 141724 C=16 msprof 对比 batch=16 步的 kernel 形态。

### 5.3 三配置 msprof 横比（C=8）

| 维度 | 113621 | 121746 | 141724 |
|---|---:|---:|---:|
| Decode TPS | 86.78 | 99.25 | 145.33 |
| NPU busy% | 25% | 31% | 50% |
| MatMul calls/s | 1,513 | 1,934 | 3,321 |
| Stream 数 | 38 | 2 | 2 |

完整分析见 [`analysis/report.md`](../analysis/report.md)。

---

## 6. 验证步骤（更新）

1. [x] scheduler batch log：121746 vs 141724，C=8 / C=16  
2. [ ] 141724 C=100 抽样（`VLLM_CASE01_PROFILE_EVERY=50`）  
3. [x] msprof C=8：121746 vs 141724（§5.1）  
4. [ ] msprof C=16：141724 batch=16 步  
5. [ ] NPU util 时序（xperf monitoring 或 msprof 连续采集）

---

## 7. 闭合根因还需（P0）

| 优先级 | 证据 | 用途 |
|---|---|---|
| P0 | msprof 相对 xperf 的起止时间 | 排除 H7.3 窗口偏差 |
| P0 | profile 窗口内实际 output token 数 | 精确 per-token 分母 |
| P1 | 141724 vs 121746 `event=dispatch` 日志（C=8） | 验证 bucket=8 capture 路径 |
| P1 | MindStudio Overlap Free 占比（稳态 10s） | 验证 gap 假设 |

---

## 8. 状态

| 子问题 | 状态 |
|---|---|
| Q07 C≥16（batch=16） | **证实**（scheduler log） |
| Q07 C=8（同 batch，TPS +46%） | **现象证实 / 根因开放**（§5.4 归一化） |
| C=16 msprof / C=100 log | 待补 |
