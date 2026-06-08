# Exp04: 四引擎竞争格局（Q04 / Q01 / Q05 入口）

> **问题**：Q04 — 优化后 vLLM 相对 MindIE 赢在哪、输在哪？  
> **数据**：四组 xperf CSV（i20-o10，C=1～100）  
> **状态**：桌面分析完成；kernel/scheduler 机制待 msprof / 日志

---

## 1. 分析目的

避免笼统结论「vLLM 落后 MindIE」。在 **同一 workload** 下按并发分段，明确：

1. 哪个引擎在哪个并发段领先？
2. 优化链（113621 → 121746 → 141724）闭合了哪些 gap？
3. 剩余最大缺口指向哪个问题（Q01 / Q05 / Q06）？

---

## 2. 四引擎与 test_id

| 标签 | test_id | 关键配置 |
|---|---|---|
| MindIE | `112524` | `maxBatchSize=4` |
| vLLM 原版 | `113621` | 无 graph，`max-num-seqs=8` |
| vLLM cudagraph | `121746` | FULL graph，`max-num-seqs=8` |
| vLLM 满配 | `141724` | FULL graph，`max-num-seqs=128` |

---

## 3. 并发分段总览

### 3.1 段 A：低并发（C=1～4）— MindIE 全面领先

| C | 指标 | MindIE | 113621 | 121746 | 141724 | 141724/MindIE |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Prefill TPS | 86.9 | 36.9 | 49.5 | 75.9 | 0.87× |
| 1 | Decode TPS | 27.0 | 11.5 | 15.4 | 23.6 | 0.87× |
| 1 | TTFT (ms) | 58 | 200 | 163 | 117 | — |
| 4 | Prefill TPS | 388.2 | 143.8 | 179.1 | 248.9 | 0.64× |
| 4 | Decode TPS | 120.8 | 44.8 | 55.8 | 77.5 | 0.64× |

**结论**：

- **最大未闭合 gap**：低并发 **Prefill**（C=1 MindIE 为 113621 的 **2.36×**）。
- 优化链对低并发有帮助：113621 → 141724 Prefill **+106%**，但仍落后 MindIE **14%**（C=1）。
- Decode 低并发同样 MindIE 领先；141724 仍未追平（C=1：23.6 vs 27.0）。

→ **主攻 Q01**（MindIE prefill/decode kernel 或路径优势）。

---

### 3.2 段 B：交叉段（C=6～8）— vLLM 满配开始反超

**Decode TPS 交叉点**：141724 在 **C=6** 首次超过 MindIE（121.6 vs 115.5）。

| C | Decode TPS MindIE | 141724 | 胜者 | 141724 E2E / MindIE E2E |
|---:|---:|---:|---|---:|
| 6 | 115.50 | 121.63 | 141724 | 0.94×（更低） |
| 8 | 126.89 | 145.33 | 141724 | **0.85×**（更低） |

| C | Prefill TPS @ C=8 | vs MindIE |
|---:|---:|---|
| MindIE | 407.7 | 1.00× |
| 113621 | 278.8 | 0.68× |
| 121746 | 318.9 | 0.78× |
| 141724 | **466.9** | **1.15×**（反超） |

**结论**：

- C=8 时 141724 在 **Decode、Prefill、E2E** 三项均优于 MindIE——这是 Q04 的「优化成功区间」。
- 121746（仅 graph）在 C=8 仍落后 MindIE Decode **22%**；gap 闭合主要靠 **max-num-seqs=128**（141724），与 Q07 一致。

---

### 3.3 段 C：高并发（C≥10）— 两套完全不同的扩展曲线

#### MindIE：Decode 平台化 + 单请求延迟恶化

| C | Decode TPS | TPOT (ms) | TTFT (ms) | E2E (s) |
|---:|---:|---:|---:|---:|
| 8 | 126.9 | 60.8 | 74 | 0.62 |
| 16 | 127.0 | 126.2 | 81 | 1.22 |
| 50 | 125.4 | 388.4 | 356 | 3.85 |
| 100 | 123.9 | 394.3 | **2342** | **5.89** |

- C≥8 Decode TPS：**114～128 tokens/s**（波动 <11%）→ **平台化**（P2）。
- C=4→8：TPOT **30→61 ms**（约 2×）；C=8→16：**61→126 ms**（约 2×）。
- 高并发 **TTFT 爆炸**（C=100 达 2.3s），而 Decode TPS 仍 ~124 → 瓶颈在 **排队/调度**，非 decode kernel 算力上限。

→ **主攻 Q05 / Q06**（`maxBatchSize=4` + `maxQueueDelayMicroseconds` 语义）。

#### 141724：吞吐非线性扩展 + E2E 仍可控

| C | Decode TPS | vs MindIE | E2E (s) | vs MindIE E2E |
|---:|---:|---:|---:|---:|
| 16 | 295.7 | 2.33× | 0.48 | 0.40× |
| 50 | 656.0 | 5.23× | 0.72 | 0.19× |
| 100 | 806.8 | 6.51× | 1.16 | 0.20× |

- 系统吞吐远超 MindIE，单请求 E2E 在高并发仍显著更低（C=100：1.16s vs 5.89s）。
- **不能混谈**：MindIE 平台化是 **系统 decode 吞吐封顶**；141724 是 **scheduler 扩展 + 大 batch graph**。

---

## 4. 优化链 gap 闭合进度（相对 MindIE @ C=8）

| 指标 | 113621/MindIE | 121746/MindIE | 141724/MindIE |
|---|---:|---:|---:|
| Prefill TPS | 0.68× | 0.78× | **1.15×** |
| Decode TPS | 0.68× | 0.78× | **1.15×** |
| E2E mean | 1.42×（更差） | 1.24× | **0.85×**（更好） |

```text
113621 ──graph──► 121746 (+14% decode @C=8) ──max_seqs=128──► 141724 (+46% vs 121746, 反超 MindIE)
```

---

## 5. 问题映射（下一步该打哪个）

| 并发段 | 现象 | 优先问题 | 建议证据 |
|---|---|---|---|
| **C=1～4** | MindIE Prefill/Decode 全面领先 | **Q01** | MindIE msprof C=1 vs 113621 |
| **C=6～8** | 141724 反超；121746 仍弱 | Q07（已部分闭合） | — |
| **C≥10 MindIE** | Decode ~127 平台、TPOT↑↑ | **Q05, Q06** | MindIE batch 日志；xperf TTFT/TPOT 拆解 |
| **全段 vLLM 原版** | NPU util 23～30% | **Q02** | 113621 msprof（已有）+ MindIE 对照 |
| **C≥10 141724** | 吞吐极高 | Q04 已描述 | 可选 C=16 msprof |

---

## 6. MindIE 平台化与 TPOT 拆解（Q05/Q06 入口，仅 xperf）

### 6.1 观察

MindIE 在 C≥8 时：

- **系统 Decode TPS** 几乎不变（~125 tokens/s）。
- **单请求 TPOT** 随并发近似线性恶化（C=100 时 TPOT ≈ 394ms，约为 C=4 的 **13×**）。
- **TTFT** 在高并发比 TPOT 更极端（C=100 TTFT 2.3s）。

### 6.2 初步推断（待 scheduler 日志验证）

| 信号 | 可能含义 |
|---|---|
| Decode TPS 平台 | `maxBatchSize=4` 限制系统每步产出；并发↑不增加 batch 上限 |
| TPOT 线性上升 | 队列等待时间摊入 TPOT；每 token 实际 compute 可能变化不大 |
| TTFT 高并发爆炸 | prefill 与 decode 争抢 / 排队延迟主导 |

### 6.3 与 vLLM 141724 对比的含义

141724 在 C=100：Decode **807** tokens/s、TPOT **47ms**、E2E **1.16s**。  
MindIE 在 C=100：Decode **124** tokens/s、TPOT **394ms**、E2E **5.89s**。

→ 两侧 **不是同一套 scheduler 旋钮**（`maxBatchSize=4` vs `max-num-seqs=128`），Q05/Q06 需在 MindIE 侧单独建模，不能与 vLLM 优化路径混谈。

---

## 7. 下一步行动（按优先级）

### 立即可做（已有数据）

- [x] 本文件：四引擎竞争格局
- [ ] Q02：113621 vs 121746 Timeline Free 占比（本地 msprof）
- [ ] Q05/Q06：从 `individual_metrics.json` 做 TTFT/TPOT 分位数曲线（可选脚本）

### 需一次采集（ROI 最高）

- [ ] **MindIE msprof C=1**：对 113621，闭合 Q01 prefill gap
- [ ] **MindIE msprof C=8**：对 MindIE 平台化区间，闭合 Q02/Q05

采集建议见 [`../analysis/missing_evidence.md`](../analysis/missing_evidence.md)。

---

## 8. 状态

**Q04 桌面分析完成** — 竞争区间与问题映射已明确；机制层依赖 Q01 msprof + Q05/Q06 MindIE 日志。
