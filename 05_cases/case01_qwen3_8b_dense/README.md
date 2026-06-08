# Case01: Qwen3-8B Dense on Ascend

> **状态**：主线 Case  
> **数据原则**：指标来自 `results/xperf-results/`，不手写编造  
> **工作方式**：现象 → 问题 → 假设 → 证据 → 结论

---

## 1. Case 目标

以 Qwen3-8B dense 在 Ascend 上 **MindIE vs Ascend vLLM** 的性能差异为主线，打穿 scheduler、graph、kernel、profile 机制。

---

## 2. 已完成的测试（xperf 导出在库内）

| test_id | 引擎 | 说明 |
|---|---|---|
| `xperf_qwen3-8b_20260605_112524` | MindIE | baseline |
| `xperf_qwen3-8b_20260605_113621` | Ascend vLLM | baseline |
| `xperf_qwen3-8b_20260605_121746` | Ascend vLLM | cudagraph bucket ~13 |
| `xperf_qwen3-8b_20260605_141724` | Ascend vLLM | cudagraph + **max_num_seqs=128** |

Workload：**i20-o10**，并发 `1,2,3,4,6,8,10,12,16,24,32,50,75,100`。  
详见 [`workload.md`](workload.md)、[`results/raw_results.md`](results/raw_results.md)。

---

## 3. 已确认现象（摘要）

- MindIE Prefill/Decode 吞吐全程高于 vLLM 原版（P1）
- MindIE Decode ~127 tokens/s 平台化；C≥8 后 TPOT/E2E 显著恶化（P2, P4）
- cudagraph 提升 vLLM 但仍落后 MindIE（P3）
- vLLM NPU util 23～30% vs MindIE 42～64%（手工记录，P6）
- max_num_seqs=128（141724）高并发吞吐与 121746 差异极大；C≥16 机制已闭合，**C=8 额外收益根因仍开放**（见 report §6.5）

详见 [`analysis/phenomenon.md`](analysis/phenomenon.md)。

---

## 4. 核心问题

| ID | 问题 | 优先级 | 状态 |
|---|---|---|---|
| Q01 | MindIE prefill 为什么优于 Ascend vLLM？ | P0 | Open |
| Q02 | Ascend vLLM NPU util 为什么低？ | P0 | Open |
| Q03 | graph batch size 优化为什么有效？ | P0 | **证实**（log + msprof，见 exp03 / report） |
| Q04 | 优化后 vLLM 为什么仍落后 MindIE？ | P0 | **桌面分析完成**（见 exp04）；低并发仍输 MindIE |
| Q05 | MindIE decode TPS 为什么平台化？ | P1 | **现象归纳**（见 exp05）；机制 Open |
| Q06 | 高并发 MindIE TPOT/E2E 上升来自哪里？ | P1 | **现象归纳**（见 exp05）；机制 Open |
| Q07 | max_num_seqs=128 改变了什么？ | P1 | **C≥16 证实**；**C=8 现象证实 / 根因开放**（exp07 §5.4） |

---

## 5. 建议切入顺序（2026-06-05）

**主线：Ascend vLLM 参数 → 机制 → Profile**

1. [x] **Q03**：log + msprof → [`experiments/exp03_graph_hit_rate.md`](experiments/exp03_graph_hit_rate.md)
2. [x] **Q07**：log + msprof C=8 → [`experiments/exp07_max_num_seqs.md`](experiments/exp07_max_num_seqs.md)
3. [x] **综合报告** → [`analysis/report.md`](analysis/report.md)
4. [x] **Q04**：四引擎竞争格局 → [`experiments/exp04_competitive_landscape.md`](experiments/exp04_competitive_landscape.md)
5. [x] **Q05/Q06 入口**：MindIE 平台化 xperf 归纳 → [`experiments/exp05_mindie_platform.md`](experiments/exp05_mindie_platform.md)
6. **Q01/Q02**：MindIE msprof C=1 + C=8（下一采）
7. **Q05/Q06 机制**：MindIE scheduler 日志

配置详情：[`env.md`](env.md)

---

## 6. 目录导航

```
case01_qwen3_8b_dense/
├── README.md
├── env.md / workload.md
├── results/
│   ├── raw_results.md          ← 汇总表（从 JSON 生成）
│   ├── xperf-results/          ← xperf 原始导出
│   ├── mindie.csv
│   ├── vllm_baseline.csv
│   ├── vllm_cudagraph.csv
│   └── vllm_max_num_seqs128.csv
├── experiments/
│   ├── exp03_graph_hit_rate.md
│   ├── exp04_competitive_landscape.md  ← Q04 竞争格局
│   ├── exp05_mindie_platform.md        ← Q05/Q06 入口
│   └── exp07_max_num_seqs.md
└── analysis/
    ├── report.md
    ├── phenomenon.md
    ├── hypothesis.md
    └── missing_evidence.md
```

---

## 7. 本 Case 产出（进行中）

- [x] xperf 原始数据入库
- [x] 现象 / 假设 / 缺失证据文档
- [x] 四组 test 配置确认（`env.md`）
- [x] `src/vllm` + `src/vllm-ascend` 入库
- [x] CASE01_PROFILE 插桩 + Q03/Q07 日志
- [x] msprof 三组 C=8（`qwen35-8b-profile/`）
- [x] 综合报告 [`analysis/report.md`](analysis/report.md)
- [x] Q07 C=8 归一化分析（per-token / per-replay，report §6.5）
- [ ] Q07 C=8 根因闭合（搁置）
- [x] Q04 竞争格局 + Q05/Q06 xperf 归纳（exp04 / exp05）
- [ ] **MindIE msprof C=1 + C=8**（下一采，闭合 Q01/Q02）
- [ ] MindIE scheduler 日志（Q05/Q06 机制）
- [ ] 141724 C=16 msprof（可选）
