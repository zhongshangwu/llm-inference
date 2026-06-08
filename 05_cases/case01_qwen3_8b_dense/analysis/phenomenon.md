# Phenomenon Analysis — Case01

> **原则**：只记录 xperf 数据支持的现象。机制解释放在 [`hypothesis.md`](hypothesis.md)。  
> **数据**：[`results/raw_results.md`](../results/raw_results.md)（来源 `xperf-results/*/summary_metrics.json`）

---

## P1: MindIE Prefill / Decode 吞吐全程高于 vLLM 原版

对比对象：MindIE（112524）vs Ascend vLLM 原版（113621）。

| 并发 | MindIE Prefill | vLLM Prefill | MindIE Decode | vLLM Decode |
|---:|---:|---:|---:|---:|
| 1 | 86.87 | 36.87 | 27.04 | 11.48 |
| 8 | 407.70 | 278.82 | 126.89 | 86.78 |
| 100 | 397.94 | 286.11 | 123.85 | 89.05 |

MindIE 在所有 14 个并发点上 Prefill TPS 和 Decode TPS 均高于 vLLM 原版。

---

## P2: MindIE Decode 吞吐在 C≥8 平台化

| 并发 | MindIE Decode TPS |
|---:|---:|
| 8 | 126.89 |
| 12 | 127.08 |
| 16 | 127.01 |
| 32 | 125.50 |
| 100 | 123.85 |

C≥8 后 MindIE Decode TPS 稳定在 **~127 tokens/s**（波动 < 3%），不随并发继续线性增长。

MindIE Prefill 峰值在 C=8～24（约 407～410 tokens/s）；vLLM 原版 Prefill 峰值在 C=12（376.77 tokens/s）。

---

## P3: cudagraph batch size 优化提升 vLLM，但仍落后 MindIE

对比对象：vLLM 原版（113621）vs vLLM cudagraph（121746，bucket ~13）。

Decode TPS 提升示例：

| 并发 | 原版 | cudagraph | 提升 |
|---:|---:|---:|---:|
| 1 | 11.48 | 15.41 | +34% |
| 8 | 86.78 | 99.25 | +14% |
| 32 | 85.56 | 108.95 | +27% |
| 100 | 89.05 | 108.63 | +22% |

优化后 vLLM 仍全面低于 MindIE（C=100：108.63 vs 123.85）。

C=6 时 cudagraph 版 Prefill（263.75）反而低于原版（268.05），说明优化并非全并发单调受益。

---

## P4: C≤6 时 MindIE 单请求延迟优于 vLLM；C≥8 后 MindIE TPOT 显著上升

用 **TPOT**（Time Per Output Token，xperf `results_tpot_s_mean`）衡量 decode 步延迟：

| 并发 | MindIE TPOT | vLLM 原版 TPOT |
|---:|---:|---:|
| 1 | 0.0288 | 0.0690 |
| 3 | 0.0302 | 0.0710 |
| 6 | 0.0496 | 0.0478 |
| 8 | 0.0608 | 0.0641 |
| 16 | 0.1262 | 0.0549 |
| 32 | 0.2570 | 0.0769 |

- **C≤3**：MindIE 每 token decode 时间明显低于 vLLM。
- **C=6**：两者 TPOT 接近（MindIE 略高）。
- **C≥8**：MindIE TPOT 快速上升（C=16 达 0.126s，C=32 达 0.257s），而 vLLM 维持在 0.05～0.08s 区间。

同期 MindIE Decode **吞吐**却保持平台化（P2）——吞吐上升/稳定与单请求 TPOT 恶化同时出现。

**E2E 延迟**（仍低于 vLLM 原版，但 MindIE 自身恶化明显）：

| 并发 | MindIE E2E | vLLM E2E |
|---:|---:|---:|
| 1 | 0.3169 | 0.8210 |
| 6 | 0.5119 | 0.6986 |
| 8 | 0.6209 | 0.8812 |
| 32 | 2.4401 | 3.1869 |
| 100 | 5.8910 | 5.9800 |

MindIE E2E 从 C=6→C=8 跳升（0.51→0.62s），C=32 达 2.44s。

---

## P5: vLLM 高并发 TTFT 恶化严重

| 并发 | MindIE TTFT | vLLM 原版 TTFT | vLLM cudagraph TTFT |
|---:|---:|---:|---:|
| 8 | 0.0739 | 0.3046 | 0.2498 |
| 32 | 0.1267 | 2.4952 | 1.9810 |
| 100 | 2.3420 | 5.3294 | 4.4146 |

vLLM 在 C≥16 时 TTFT 急剧恶化；cudagraph 有缓解但未根治。

---

## P6: NPU 利用率（手工记录，非 xperf 导出）

| 引擎 | NPU 利用率 |
|---|---|
| MindIE | 42～64% |
| Ascend vLLM 原版 | 23～30% |

来源：测试时手工记录。xperf `monitoring_metrics.json` 当前为空 stages，**不能**从导出 JSON 复现此数据。

---

## P7: max_num_seqs=128 带来与 121746 截然不同的扩展行为（Q07）

test_id：`xperf_qwen3-8b_20260605_141724`。  
配置（已确认）：与 `121746` 相同 `compilation-config`，仅 **`max-num-seqs` 8→128**。

与 MindIE 对比（节选）：

| 并发 | 141724 Decode | 121746 Decode | MindIE Decode | 141724 E2E | MindIE E2E |
|---:|---:|---:|---:|---:|---:|
| 8 | 145.33 | 99.25 | 126.89 | 0.5287 | 0.6209 |
| 16 | 295.69 | — | 127.01 | 0.4823 | 1.2165 |
| 100 | 806.80 | 108.63 | 123.85 | 1.1567 | 5.8910 |

**直接推论**：

- **C≥16**：相对 `121746`，差异来自 **scheduler 并发上限** + 更大 graph bucket（log 已证实 batch=16）。
- **C=8**：scheduler batch 同为 8，但 141724 TPS 仍高 +46% — **现象已证实，根因未闭合**（见 msprof 归一化：replay/s +89%，非「HBM 更高所以更快」）。
- `121746` 时 bucket `>8` 不可达；`141724` 才启用大 batch graph。
- 高并发 **系统 Decode TPS** 可远超 MindIE，但 **单请求 E2E** 仍可能优于 MindIE（C=100），不能与吞吐混谈。

见 [`../experiments/exp07_max_num_seqs.md`](../experiments/exp07_max_num_seqs.md)、[`report.md`](report.md) §6.5。

---

## 竞争格局（Q04，详见 exp04）

| 并发段 | 谁领先 | 关键数字 |
|---|---|---|
| C=1～4 | **MindIE** | C=1 Prefill：MindIE 为 113621 的 **2.36×** |
| C=6～8 | **141724** 开始反超 | C=6 Decode 交叉；C=8 E2E 为 MindIE **0.85×** |
| C≥10 系统吞吐 | **141724** | C=100 Decode **807** vs MindIE **124** tokens/s |
| C≥10 MindIE 单请求 | MindIE **差** | C=100 E2E **5.89s** vs 141724 **1.16s** |

---

## 现象 → 问题映射

| 现象 | 问题 |
|---|---|
| P1 | Q01 |
| P2, P6 | Q05 |
| P3 | Q03 |
| P4 | Q06 |
| P5 | Q01, Q06 |
| P6 | Q02 |
| P7 | Q07 |
