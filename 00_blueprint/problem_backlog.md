# Problem Backlog

> Case01 数据真源：[`05_cases/case01_qwen3_8b_dense/results/raw_results.md`](../05_cases/case01_qwen3_8b_dense/results/raw_results.md)

---

## P0: Case01 主线

| ID | 问题 | 状态 | 证据 | 文档 |
|---|---|---|---|---|
| Q01 | MindIE prefill 为什么优于 Ascend vLLM？ | Open | op summary / timeline | [hypothesis H3](../05_cases/case01_qwen3_8b_dense/analysis/hypothesis.md) |
| Q02 | Ascend vLLM NPU util 为什么低？ | Open | msprof timeline | [hypothesis H4](../05_cases/case01_qwen3_8b_dense/analysis/hypothesis.md) |
| Q03 | graph batch size 优化为什么有效？ | Open | graph 日志 / profile | [exp03](../05_cases/case01_qwen3_8b_dense/experiments/exp03_graph_hit_rate.md) |
| Q04 | 优化后 vLLM 为什么仍落后 MindIE？ | Open | 多层对比 | 待建 root_cause.md |
| Q05 | MindIE decode TPS 为什么平台化？ | Open | profile / HBM | [phenomenon P2](../05_cases/case01_qwen3_8b_dense/analysis/phenomenon.md) |
| Q06 | 高并发 MindIE TPOT/E2E 为什么上升？ | Open | TPOT 已有；scheduler 待补 | [exp01](../05_cases/case01_qwen3_8b_dense/experiments/exp01_itl_supplement.md) |

## P1: Case01 深入

| ID | 问题 | 状态 | 证据 |
|---|---|---|---|
| Q07 | max_num_seqs=128（141724）改变了什么？ | Open | 配置 diff + scheduler 日志 |
| Q08 | max_num_batched_tokens 影响？ | Open | 参数扫描 |
| Q09 | block_size 对 paged attention 影响？ | Open | KV 分析 |
| Q10 | sampling 同步开销？ | Open | timeline |
| Q11 | AICPU fallback？ | Open | msprof |
| Q12 | prefill 差距来自 attention 还是 GEMM？ | Open | op summary |

## P2: 扩展 Case

| ID | 问题 | Case |
|---|---|---|
| Q13 | A3B 低并发为什么比 8B 差？ | Case02 |
| Q14 | MOE graph capture 为什么更难？ | Case02 |
| Q15 | HCCL 在 MOE 中占比？ | Case02 |
| Q16 | VLM visual tokens 对 TTFT 影响？ | Case03 |
| Q17 | Ascend vs NV 差异来源？ | Case04 |

## 当前行动焦点

**Q03**（113621 vs 121746）→ 需源码 + msprof + graph 配置
