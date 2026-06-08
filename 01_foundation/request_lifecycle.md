# LLM Request Lifecycle

> 理解请求生命周期是分析 scheduler、graph、KV cache 的基础。

---

## 1. 完整生命周期

```text
client request
  → tokenizer
  → waiting queue
  → scheduler
  → KV cache allocate
  → prefill
  → first token
  → running queue
  → decode loop
  → sampling
  → streaming output
  → finish
  → free KV cache
```

---

## 2. 两阶段特征

| 阶段 | 计算特征 | 主要瓶颈 | 关键机制 |
|---|---|---|---|
| Prefill | 大矩阵 GEMM + attention | 算力（FLOPS） | batch prompt tokens |
| Decode | 小 batch matvec + KV cache 访存 | 内存带宽 + launch overhead | graph replay, batch size |

---

## 3. TTFT 组成

$$\text{TTFT} = T_{\text{queue}} + T_{\text{schedule}} + T_{\text{prefill}} + T_{\text{sample}}$$

| 组成部分 | 可能问题 | Case01 相关 |
|---|---|---|
| $T_{\text{queue}}$ | 排队等待过久 | P6, P7（高并发 TTFT 恶化） |
| $T_{\text{schedule}}$ | scheduler overhead | Q02, Q06 |
| $T_{\text{prefill}}$ | prefill kernel 慢 | Q01 |
| $T_{\text{sample}}$ | sampling 同步 | Q10 |

---

## 4. E2E 组成

$$\text{E2E} = \text{TTFT} + \sum_{i=1}^{N-1} \text{ITL}_i$$

Decode 阶段每个 step 的 ITL 包含：

$$\text{ITL}_i = T_{\text{schedule}} + T_{\text{decode forward}} + T_{\text{sample}} + T_{\text{stream}}$$

---

## 5. 与 Case01 问题的关联

| 生命周期阶段 | 相关 Case01 问题 |
|---|---|
| waiting queue | Q06（排队 vs decode） |
| scheduler | Q02, Q05, Q07 |
| KV cache allocate | Q09 |
| prefill | Q01, Q12 |
| decode loop | Q03, Q04, Q05 |
| graph replay | Q03 |
| sampling | Q10 |
