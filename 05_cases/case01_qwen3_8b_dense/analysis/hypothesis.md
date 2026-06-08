# Hypothesis Tree — Case01

> **原则**：标注支持现象、需要证据、最小验证动作。无证据不下结论。

---

## H1: Graph Capture / Replay 差异（Q03）

### 假设（2026-06-06 最终版）

启用 13 bucket + `FULL_DECODE_ONLY` 后，decode 从默认 **PIECEWISE** graph 切到 **FULL graph replay**；C=8 时 scheduler batch 分布与 113621 相近，吞吐差主要来自 **graph 执行路径**（host `RIExecute` 次数骤降、NPU MatMul 密度上升），而非 batch 凑批差异。

### 支持现象

- P3：cudagraph（121746）相对原版（113621）Decode TPS 全面提升

### 需要证据

- [x] graph 路径：113621 `mode=PIECEWISE`×117 vs 121746 `mode=FULL`×220（C=8）
- [x] decode batch 分布：稳态均为 96 步 `batch=8`（113621/121746/141724）
- [x] msprof：`RIExecute` 9,611→326 次/31s；AI_CORE busy +26%；Stream 38→2

### 最小验证动作

见 [`../experiments/exp03_graph_hit_rate.md`](../experiments/exp03_graph_hit_rate.md)

### 状态

**证实** — log + msprof 闭合因果链

---

## H2: Scheduler 参数与语义不对称（Q05, Q06, Q07）

### 假设（初步推断，待验证）

两侧 **不是同一套 scheduler 旋钮**：

| | MindIE | Ascend vLLM |
|---|---|---|
| decode batch 上限 | `maxBatchSize=4` | `max-num-seqs=128` |
| 排队策略 | `maxQueueDelayMicroseconds=5000` 等 | `async-scheduling` |

MindIE 在 C≥8 仍维持 ~127 tokens/s 系统吞吐，但单请求 TPOT 上升（P4），可能来自队列/batch 形成方式与 vLLM 不同，而非简单的「max batch 更大」。

vLLM 侧：`max-num-seqs` 从 8→128（121746→141724）已确认为 P7 唯一变量；大 cudagraph bucket 仅在 141724 可达。

### 支持现象

- P2：MindIE Decode TPS 平台化
- P4：C≥8 后 MindIE TPOT 陡升
- P7：141724（推断 max-num-seqs=128）高并发与 121746 差异极大
- env：`maxBatchSize=4` vs `max-num-seqs=128` 已确认

### 需要证据

- [x] MindIE 侧 runtime batch（API `batch_size`，2026-06-07）
- [x] queue 等待 vs TPOT 分解（API `queue_wait_time`，2026-06-07）
- [x] 141724 vs 121746 scheduler batch（vLLM 侧，C=8/16）

### 状态

**部分闭合** — MindIE H5a/H6a trace 实锤；H6b prefill 排队已部分闭合；vLLM 侧 batch 已有 log

---

## H3: Attention / GEMM Kernel 差异（Q01）

### 假设

MindIE prefill/decode kernel 在 Ascend 上更优；vLLM paged attention 路径未充分优化。

### 支持现象

- P1：全并发 Prefill/Decode 落后，低并发差距最大（C=1 Prefill 2.4×）

### 需要证据

- [ ] msprof op summary（MindIE vs vLLM，C=1 / C=8）
- [ ] attention / matmul 算子耗时占比

### 状态

Open

---

## H4: Runtime / Host Overhead（Q02）

### 假设

vLLM host 调度与 launch overhead 导致 NPU idle 偏高；PIECEWISE 路径下 `RIExecute` 碎片化是主要来源之一。

### 支持现象

- P6：NPU util 23～30% vs MindIE 42～64%

### 需要证据

- [x] msprof：113621 `RIExecute` 9,611 次 vs 121746 326 次；38 stream vs 2
- [x] msprof：113621 NPU busy 25% vs 141724 50%（优化后路径）
- [ ] msprof timeline NPU active/idle 可视化
- [ ] MindIE 侧 NPU busy 对比

### 状态

**部分证实** — PIECEWISE 碎片开销有量化证据；与 MindIE 差距仍待对比

---

## H5: max_num_seqs 扩大改变调度行为（Q07）

### 假设（2026-06-06 修订）

`max_num_seqs` 从 8 增至 128 后：

1. **主路径（C≥16，已证实）**：scheduler 可形成更大 decode batch → 命中更大 graph bucket → 吞吐非线性上升。
2. **副路径（C=8，现象已证实、根因开放）**：即使 batch 仍为 8、dispatch 均为 FULL，141724 TPS 仍高 +46%。归一化后 **不是**「单 token 设备成本大降」，而更像 **replay 频率上升 + 单次 replay 略快** 的组合（见 H7）。

### 支持现象

- P7：141724 在 C=16/100 的吞吐与 E2E 与前三组差异极大
- P7 @ C=8：145.33 vs 121746 99.25，scheduler batch 同为 8

### 需要证据

- [x] 141724 与 121746 配置 diff（env.md）
- [x] scheduler batch log：C=16 时 141724 有 47 步 batch=16，121746 顶在 8
- [x] msprof C=8 归一化：replay/s +89%；AI_CORE/replay −16%；AI_CORE/token +8%（见 report §6.5）
- [ ] profile 窗口精确 token 数 + 起止时间对齐
- [ ] 141724 vs 121746 dispatch 日志（C=8）
- [ ] 141724 C=100 抽样 log

### 状态

**部分证实** — C≥16 主路径闭合；C=8 副路径归一化有线索，根因未闭合

---

## H7: 121746 → 141724 @ C=8 副路径（Q07 子树）

> 父假设：H5 副路径。完整数据见 [`report.md`](report.md) §6.5–§6.8、[`exp07` §5.4](../experiments/exp07_max_num_seqs.md)。

### H7.1 单位 token 计算效率提升

**预期**：AI_CORE/token↓，HBM/token↓，attention duration↓（同 shape）。

**当前**：AI_CORE/token 3.31→3.58 ms（+8%）；HBM/token +15%；attention p50 33.7→21.3µs（同 hash）。

**状态**：**弱支持** — kernel duration 下降，但 per-token 总设备成本几乎不变。

### H7.2 step 间 gap 减少

**预期**：replay/s↑，replay 间隔↓，Overlap Free↓。

**当前**：replay/s 10.8→20.5（+89%）；间隔 92.5→48.8 ms；EventSync/token **+6.4×**（反证：不是 sync 更少）。

**状态**：**强支持** replay 更密；sync 绝对量更高但被更高 replay 频率覆盖。

### H7.3 profile 窗口不可比

**预期**：隐含 TPS（replay/s×8）与 xperf 偏差大；warmup 占比不同。

**当前**：141724 隐含 TPS 163.8 vs xperf 145.33。

**状态**：**待排除** — 需 msprof 相对 xperf 起止时间。

### H7.4 max-num-seqs 改变 runtime / graph 资源布局

**预期**：bucket=8 的 capture 路径、TaskUpdate、workspace 不同。

**当前**：TaskUpdate 11.7k→22.4k；无 dispatch 日志。

**状态**：**开放** — 需 CASE01 `event=dispatch` + 可选 workspace dump。

---

## H5a / H6a: MindIE 平台化与 TPOT（Q05 / Q06）

见 [`../experiments/exp05_mindie_platform.md`](../experiments/exp05_mindie_platform.md) §4–§4.6（benchmark + mstx C=8/16/50）。

| 假设 | 状态 | 证据 |
|---|---|---|
| H5a：`maxBatchSize=4` → 每步 batch=4 → 系统 TPS ≈ 4/T_step | **证实** | API + mstx batch=4 占 92–99%；step 36ms → TPS ~111 |
| H6a：TPOT ≈ queue；(C/4)×T_step；compute ~flat | **证实** | mstx gap 72/143/433ms；forward 27.7ms flat |
| H6b：TTFT 升来自 prefill 排队，非 prefill kernel | **部分闭合** | mstx prefill forward ~36ms flat；TTFT 代理 117→971ms |

---

## 切入优先级

```
Q03 (H1)  证实          ← exp03
Q07 (H5)  C≥16 证实     ← exp07；C=8 搁置
Q04       桌面完成      ← exp04
Q05/Q06   H5a/H6a 证实    ← exp05 §4.6 mstx trace
  ↓
Q01/Q02   下一采        ← MindIE msprof C=1 + C=8
```
