# Exp01: TPOT / ITL 延迟归因

> **问题**：Q06 — 高并发 MindIE TPOT/E2E 上升来自 queue 还是 decode step？  
> **状态**：部分完成（xperf 已含 TPOT/ITL）；待补 scheduler 分解

---

## 1. 已有数据（xperf）

`summary_metrics.json` 已包含：

- `results_tpot_s_mean` — 每输出 token 平均耗时
- `results_inter_token_latency_s_mean` — token 间隔
- `results_ttft_s_mean` — 首 token
- `results_end_to_end_latency_s_mean` — 端到端

见 [`results/raw_results.md`](../results/raw_results.md) 中 TPOT/ITL 表。

---

## 2. 已观察到的现象

MindIE TPOT：

| C | TPOT (s) |
|---:|---:|
| 1 | 0.0288 |
| 6 | 0.0496 |
| 8 | 0.0608 |
| 16 | 0.1262 |
| 32 | 0.2570 |

C≥8 后 TPOT 陡升，而 Decode 系统吞吐平台化（~127 tokens/s）。

**说明**：TPOT 上升可直接量化 decode step 变慢；但 **queue 等待** 是否贡献 TTFT/E2E 上升，仍需 scheduler 日志分解。

---

## 3. 待做

- [ ] 从 `individual_metrics.json` 画 P50/P95 TPOT 分布（不仅 mean）
- [ ] 对比 MindIE vs vLLM 在同 C 下的 ITL P95
- [ ] scheduler 日志：queue 等待 vs batch 执行时间

---

## 4. 分析框架

```
若 TTFT↑ 且 TPOT 稳定  →  排队主导
若 TTFT↑ 且 TPOT 也↑   →  decode step / batch 变大主导
```

当前数据倾向后者（MindIE C≥8 TPOT 与 E2E 同步上升）。
