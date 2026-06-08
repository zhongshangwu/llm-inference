# Exp05: MindIE Decode 平台化与 TPOT 恶化（Q05 / Q06 入口）

> **问题**：Q05 — Decode TPS 为何平台化？Q06 — 高并发 TPOT/E2E 上升来自哪里？  
> **数据**：`results/mindie.csv`（xperf `112524`）；benchmark 补采 `20260607_*`；mstx `qwen35-8b-profile/mindie/{mstx,mstx-C16,mstx-C50}`  
> **状态**：H5a/H6a **trace 实锤**；H6b prefill 排队 **部分闭合**（mstx §4.6）

---

## 1. 现象（P2 / P4）

### 1.1 Decode TPS 平台化（Q05）

C≥8 时 MindIE 系统 Decode TPS 稳定在 **~125 tokens/s**：

| C | Decode TPS |
|---:|---:|
| 8 | 126.89 |
| 16 | 127.01 |
| 32 | 125.50 |
| 50 | 125.36 |
| 100 | 123.85 |

极差 / 均值 < **11%** → 随并发增加 **几乎不扩展**。

### 1.2 TPOT / E2E 恶化（Q06）

| C | TPOT (ms) | vs C=4 | TTFT (ms) | E2E (s) |
|---:|---:|---:|---:|---:|
| 4 | 30.2 | 1.0× | 57 | 0.33 |
| 8 | 60.8 | 2.0× | 74 | 0.62 |
| 16 | 126.2 | 4.2× | 81 | 1.22 |
| 50 | 388.4 | 12.9× | 356 | 3.85 |
| 100 | 394.3 | 13.1× | **2342** | **5.89** |

- C=4→8：TPOT 约 **2×**（与并发翻倍同量级）→ 像 **固定 batch 下 queue 等待摊入 TPOT**。
- C≥50：TPOT 平台 ~390ms，但 **TTFT 继续升**（C=100 达 2.3s）→ 高并发 pain 不只在 decode step，**prefill 排队** 贡献大。

---

## 2. 假设

| ID | 假设 | 状态 | 关键证据 |
|---|---|---|---|
| H5a | `maxBatchSize=4` 封顶每步 decode 产出 → 系统 Decode TPS 平台 | **证实** | API + mstx batch=4；step 36ms → TPS ~111 |
| H6a | 并发↑ → queue↑ → TPOT↑；(C/4)×T_step；compute ~flat | **证实** | mstx gap 72/143/433ms；forward 27.7ms flat |
| H6b | 高 C 下 TTFT 升来自 **prefill 排队**，非 prefill kernel 变慢 | **部分闭合** | mstx：prefill `forward` ~36ms flat；http→首 decode 117→971ms |

---

## 3. MindIE vs Ascend vLLM：可比较的性能点

同一 workload（i20-o10）、同一硬件（Atlas 800I A2 / TP=1）、同一 xperf 脚本。  
**可比**：系统吞吐、单请求延迟、稳态单步 compute（mstx `forward`）。  
**不可直接比**：batch 形成机制（`maxBatchSize=4` vs `max-num-seqs`）、graph 路径、msprof 算子形态。

### 3.1 系统吞吐（xperf `112524` / `113621` / `141724`）

| C | MindIE Prefill | 113621 Prefill | 141724 Prefill | MindIE Decode | 113621 Decode | 141724 Decode |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 86.9 | 36.9 | 75.9 | 27.0 | 11.5 | 23.6 |
| 8 | 407.7 | 278.8 | **466.9** | **126.9** | 86.8 | **145.3** |
| 16 | 408.1 | 370.2 | **950.0** | **127.0** | 115.2 | **295.7** |
| 50 | 402.8 | 275.3 | **2107.8** | **125.4** | 85.7 | **656.0** |
| 100 | 397.9 | 286.1 | **2592.3** | **123.9** | 89.1 | **806.8** |

- **MindIE**：Prefill/Decode **全程高于 113621**；Decode **C≥8 平台 ~125**（mstx 实测 ~111 token/s，§4.6）。
- **141724**：C≥16 后 Prefill/Decode **随 C 线性扩展**（`max-num-seqs=128`）。
- **可比结论**：MindIE **低并发 kernel 更优**；**高并发系统扩展性远不如 141724**。

### 3.2 单请求延迟（xperf，同 C）

| C | MindIE TPOT | 113621 TPOT | 141724 TPOT | MindIE TTFT | 113621 TTFT | 141724 TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.8 | 69.0 | 28.4 | 58 | 200 | 117 |
| 8 | 60.8 | 64.1 | 36.7 | 74 | 305 | 198 |
| 16 | 126.2 | 54.9 | 30.2 | 81 | 767 | 211 |
| 50 | 388.4 | 77.2 | 38.8 | 356 | 3791 | 375 |
| 100 | 394.3 | 72.3 | 47.0 | **2342** | 5329 | 734 |

- **C≤4**：MindIE TPOT **最低**（~30ms）。
- **C≥8**：MindIE TPOT **陡升**（mstx 实锤为 queue，§4.6）；vLLM 113621/141724 **TPOT 仍 ~30–80ms**。
- **TTFT**：MindIE C=1 最优（58ms）；**C≥50 MindIE TTFT 仍升**（mstx prefill 排队，§4.6.2）。

### 3.3 机制层对照（mstx 仅 MindIE；vLLM 来自 exp03/exp07）

| 维度 | MindIE（mstx 实测） | vLLM 113621 | vLLM 141724 |
|---|---|---|---|
| decode batch 上限 | **恒 4**（92–99% 步） | 8（C=8 稳态） | 16–128（随 C） |
| 系统 decode step 周期 | **~36ms flat** | ~92ms（C=8） | ~22ms（C=8，graph） |
| 稳态 `forward` | **~28ms flat** | 待 msprof | 待 msprof |
| 单请求 token 间隔 | **(C/4)×36ms** | 低（大 batch） | 低（大 batch） |
| 系统 Decode TPS vs C | **平台 ~111–127** | 平台 ~86–89 | **扩展至 800+** |

**解释 Q05/Q06 不能用 vLLM graph/max_seqs 机制**；MindIE 需在 `maxBatchSize=4` + queue 模型下单独分析。

---

## 4. Benchmark 补采（2026-06-07，`MINDIE_LLM_BENCHMARK_ENABLE=1`）

### 4.1 每步 `batch_size`（H5a）

三个并发点、单请求 10 个 decode token，`usage.batch_size` **均为** `[4,4,4,4,4,4,4,4,4,4]`。

**结论**：运行时 decode batch **恒等于** 配置 `maxBatchSize=4`，与 `Scheduler::Schedule` 中 decode budget 一致（见 [`deep_dive_mindie_inference_stack_and_profiling.md`](../../../docs/deep_dive_mindie_inference_stack_and_profiling.md) §3.2）。

### 4.2 `queue_wait_time` vs TPOT（H6a）

`queue_wait_time` 单位为 **μs**（源码 `llm_engine.cpp`）。下表取 **第 2–10 个 decode token** 的 queue wait 均值（跳过首 token 的 prefill→decode 过渡）：

| C | queue_wait 均值 (ms) | xperf TPOT (112524, ms) | 本次 TPOT (ms) | 系统输出 (token/s) |
|---:|---:|---:|---:|---:|
| 8 | **37** | 60.8 | 33.2 | 21.8* |
| 16 | **107** | 126.2 | 143.7 | **105.1** |
| 50 | **410** | 388.4 | 441.6 | **108.0** |

\* C=8 本次仅 50 请求、总时长 22.9s，未进入与 112524 相同的稳态吞吐；**单请求 queue/TPOT 仍有效**。C≥16 系统 ~105–108 token/s ≈ `4 / T_step`，`T_step ≈ 37ms`。

**排队模型**（饱和区，$B=4$，$T_{step}\approx 38$ ms）：

```text
queue_wait ≈ (C/B − 1) × T_step
```

| C | 模型预测 (ms) | 实测 queue_wait 均值 (ms) |
|---:|---:|---:|
| 8 | 76 | 37† |
| 16 | 114 | 107 |
| 50 | 437 | 410 |

† C=8 本次压测未饱和（系统仅 22 token/s），首步排队低于模型上限仍合理。

**结论**：TPOT 随 C 上升 **主要由 `queue_wait_time` 驱动**；C=16/50 上 queue wait 与 TPOT 同量级（107 vs 144 ms；410 vs 442 ms），**不是** decode kernel 逐步变慢。

### 4.3 示例 raw（单请求）

**C=8** — `queue_wait_time`: `[5966, 47275, 36475, …, 35329]` μs  
**C=16** — `[3550, 138831, 107266, …, 106002]` μs  
**C=50** — `[2921, 551171, 414967, …, 378831]` μs  

首 token queue wait ~3–6 ms；后续 decode token queue wait 随 C 阶梯上升。

### 4.4 TTFT 分离（H6b 线索）

| C | TTFT (ms，本次) | TTFT (ms，112524) |
|---:|---:|---:|
| 8 | 57.5 | 74 |
| 16 | 97.3 | 81 |
| 50 | 276.0 | 356 |

高 C 下 TPOT ~440 ms 已平台，**TTFT 仍从 57→276 ms 继续升** → prefill 排队与 decode queue **需分开建模**（支持 H6b 方向，未闭合）。

### 4.5 `benchmark.jsonl` compute 分解（H6a compute 分量）

`~/mindie/benchmark/mindie_benchmark.jsonl`（`MINDIE_LLM_BENCHMARK_ENABLE=1`）记录 **被调度到 worker 后** 的 `preprocess` / `forward` / `sample` / `stop`（**不含** `queue_wait_time`）。共 **251** 个请求（`endpoint_common_0`–`250`），与 C=8/16/50 三轮压测顺序一致。

**稳态 decode**（`token_idx` 2–9，跳过首 decode 步过渡）：

| 请求段（≈并发） | forward 中位 (ms) | pipeline† 中位 (ms) | preprocess 中位 (ms) |
|---:|---:|---:|---:|
| 0–49（C=8） | **25.69** | 28.56 | 0.30 |
| 50–99（C=16） | **25.71** | 28.62 | 0.30 |
| 100–149（C=50） | **27.17** | 30.20 | 0.53 |
| 150–249（C=50 续） | **27.13–27.16** | ~30.1 | ~0.53 |

† pipeline = preprocess + forward + sample + stop。

- C=8→C=16：`forward` **不变**（25.69 vs 25.71 ms）。
- C=8→C=50：`forward` 仅 **+5.8%**（25.68 vs 27.16 ms，首/末 50 请求对比）；**远小于** TPOT 从 ~33→442 ms（**13×**）或 queue wait 从 37→410 ms（**11×**）。
- 全量稳态 pipeline 中位 **29.9 ms** → 理论系统上限 `4 / 0.030 ≈ 133 token/s`，与实测 ~105–127 token/s 同量级。
- `token_idx=1`（prefill→decode 首步）`forward` ~32–36 ms，高于稳态 ~27 ms，属过渡步，**不计入**稳态 $T_{step}$。

**结论**：H6a 的「compute 步长 ~flat」**闭合** — TPOT/E2E 恶化不能归因于 ATB forward 变慢，而是 queue wait 主导。

### 4.6 msServiceProfiler trace 实锤（mstx，C=8 / 16 / 50）

数据：`qwen35-8b-profile/mindie/{mstx/1,mstx-C16,mstx-C50}/output/{batch,forward,request}.csv`（`SERVICE_PROF_CONFIG_PATH` 采集后 parse）。

> **Prefill 也在 trace 里**：`batch.csv` 的 `batch_type=Prefill` 与 `forward.csv` 的 Prefill 行同期采集；此前分析侧重 decode，且 `request.csv` 的 `queue_wait_time` 恒 0、无法直接读 TTFT，故 prefill 结论需从 `batch.csv` 时间轴推导（§4.6.2）。

#### 4.6.1 Decode：H5a / H6a trace 闭合

| 指标 | C=8 | C=16 | C=50 | 随 C |
|---|---:|---:|---:|---|
| decode `batch_size=4` 占比 | 92% | 92% | 99% | flat |
| `forward` during 中位 (ms) | 27.9 | 27.7 | 27.7 | **flat** |
| 系统 batch 间隔 (ms) | 36.0 | 36.0 | 36.0 | **flat** |
| 系统 Decode TPS（batch 计） | 99 | 101 | 112 | **平台** |
| 单请求 inter-step gap† (ms) | 72 | 143 | 433 | **∝ C** |
| E2E / token (ms) | 72.6 | 146.7 | 457.4 | **∝ C** |

† 同一 `rid` 在 `batch.csv` 相邻 Decode 步的 `start_time` 之差；与 E2E/token 比值 **0.95–0.99**。

**排队模型实锤**（$T_{step}\approx 36$ ms，$B=4$）：

```text
单请求 token 间隔 ≈ (C/B) × T_step
```

| C | 模型 (ms) | mstx gap (ms) | mstx E2E/tok (ms) | API queue_wait (ms) |
|---:|---:|---:|---:|---:|
| 8 | 72 | 72 | 73 | 37‡ |
| 16 | 144 | 143 | 147 | 107 |
| 50 | 450 | 433 | 457 | 410 |

‡ C=8 API 未饱和；mstx gap 与模型一致。

**机制图**（三份 trace 合成）：

```text
系统：每 36ms 出一批 4 token（与 C 无关）→ TPS ~111
用户：每请求等 (C/4) 个 step → TPOT ∝ C
compute：forward ~28ms 不变 → 不是 kernel 变慢
```

**读 trace 注意**：`forward.csv` 的 `bubble_time`（~8ms）是 **步内 pipeline 空泡**，不是 queue wait；queue 看 **同 rid 的 batch 间隔**。

#### 4.6.2 Prefill：H6b 部分闭合

| 指标 | C=8 | C=16 | C=50 | 随 C |
|---|---:|---:|---:|---|
| prefill batch_size 中位 | 4 | 4 | 4 | flat |
| prefill scheduled tokens/步 | ~31 | ~31 | ~31 | flat |
| prefill `forward` during (ms) | 36.2 | 36.4 | 35.9 | **flat** |
| decode `forward` during (ms) | 27.9 | 27.7 | 27.7 | flat |
| http → 首 prefill batch (ms) | 28 | 33 | **321** | **↑** |
| prefill batch → 首 decode (ms) | 95 | **248** | **636** | **↑↑** |
| http → 首 decode，TTFT 代理 (ms) | 117 | 279 | **971** | **↑↑** |

- **Prefill kernel 不慢**：`forward` ~36ms 三档 flat；每步 ~31 input tokens，`maxPrefillBatchSize=4` 与 decode 对称。
- **TTFT 恶化 = 排队**：高 C 下 http→prefill（321ms）与 prefill→decode（636ms）均大增；prefill compute 仅占 TTFT 代理 **3.7%**（C=50）。
- **与 xperf TTFT 趋势一致**（112524）：C=8 74ms → C=50 356ms → C=100 2342ms；mstx 绝对值偏高因 50 请求 burst + 非流式导出，**相对 C 缩放趋势吻合**。
- **H6b 仍开放**：`maxQueueDelayMicroseconds=5000` 对 prefill batch 形成的 **定量贡献** 待 scheduler 日志；机制上已确认 **prefill 排队独立于 decode queue**。

---

## 5. 验证步骤

1. [x] xperf 曲线：Decode TPS / TPOT / TTFT vs C（§1）
2. [x] API `batch_size` / `queue_wait_time`（§4，`MINDIE_LLM_BENCHMARK_ENABLE=1`）
3. [x] `maxBatchSize=4` 源码语义（[`deep_dive_…`](../../../docs/deep_dive_mindie_inference_stack_and_profiling.md)）
4. [x] mstx trace C=8/16/50：batch / forward / per-rid gap（§4.6）
5. [x] mstx prefill 时间轴：http→prefill→decode（§4.6.2）
6. [x] `benchmark.jsonl` 中 `forward` ms 随 C flat（§4.5）
7. [ ] MindIE msprof 同窗口：NPU busy vs ~111 token/s 平台（Q02）
8. [ ] `maxQueueDelayMicroseconds` 定量（H6b 余量）

---

## 6. 深度分析文章

源码路径、Scheduler 机制、Profiling 替代方案（不依赖 `msprof --application`）见：

→ [`docs/deep_dive_mindie_inference_stack_and_profiling.md`](../../../docs/deep_dive_mindie_inference_stack_and_profiling.md)

---

## 7. 状态

**Q05/Q06 机制已 trace 实锤（H5a/H6a）** — mstx：batch 恒 4、step 恒 36ms、forward 恒 28ms；单请求间隔 (C/4)×36ms；系统 TPS 平台 ~111。  
**H6b 部分闭合** — prefill forward flat，TTFT 恶化来自 prefill 阶段排队（http→prefill、prefill→decode）。  
**仍开放**：NPU 利用率（msprof 同窗口）、`maxQueueDelayMicroseconds` 定量、MindIE vs vLLM kernel 级 msprof 对照（Q01）。
