# Exp02: Scheduler Log Analysis

> **问题**：Q02, Q05, Q06, Q07  
> **状态**：Q05/Q06 现象见 [`exp05_mindie_platform.md`](exp05_mindie_platform.md)；机制仍 Open

---

## 1. 背景现象

- MindIE Decode TPS 平台化 ~127（C≥8）
- MindIE C≥8 后 TPOT 陡升（见 P4）
- vLLM NPU util 23～30%（手工记录）
- 141724（max_num_seqs=128）吞吐/E2E 与 baseline 差异极大

---

## 2. 假设

Batch 形成策略差异是上述现象的共同线索（**待日志验证**）。

---

## 3. 需要观测

每 scheduler step：

- `num_running_seqs` / `num_scheduled_seqs`
- `num_batched_tokens`
- waiting queue 长度

对比测试：

| 对比 | test_id |
|---|---|
| MindIE vs vLLM 原版 | 112524 vs 113621 |
| vLLM 原版 vs cudagraph | 113621 vs 121746 |
| cudagraph vs max_seqs128 | 121746 vs 141724 |

并发点：C=1, C=8, C=32

---

## 4. 阻塞项

- [ ] `src/ascend-vllm/` 入库
- [ ] MindIE scheduler 是否可观测
- [ ] 141724 配置文档化
