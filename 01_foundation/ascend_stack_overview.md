# Ascend LLM Inference Stack Overview

> Ascend 专家路线的技术底座。后续框架机制、算子、profile 分析都挂在这张图上。

---

## 1. 推理栈全景

```text
Benchmark / Client (xperf)
  ↓
MindIE  /  Ascend vLLM
  ↓
Scheduler / Engine / KV Cache Manager
  ↓
Model Runner / Graph Runner
  ↓
ATB / torch-npu / Custom Ascend Backend
  ↓
CANN Runtime / ACL / GE (Graph Engine)
  ↓
TBE Kernel / AICPU / HCCL
  ↓
Ascend NPU Hardware
  (AI Core / Cube / Vector / HBM)
```

---

## 2. 各层职责

| 层 | 职责 | 典型问题信号 |
|---|---|---|
| Benchmark | 发请求、采指标 | workload 定义不当 |
| Framework | 调度、batch 形成、KV 管理 | TTFT 恶化、batch 过小 |
| Model Runner | 模型 forward、输入准备 | host overhead |
| Graph Runner | graph capture/replay/fallback | decode TPS 低、NPU util 低 |
| ATB / Backend | Ascend 算子适配 | kernel 性能 |
| CANN / ACL / GE | runtime、图编译执行 | launch overhead |
| TBE / AICPU | 设备侧 kernel / CPU fallback | AICPU 占比高 |
| NPU Hardware | 实际计算 | HBM 带宽、Cube 利用率 |

---

## 3. Case01 中各层可能的问题

| 层 | 可能问题 | 对应假设 | 证据 |
|---|---|---|---|
| Scheduler | batch 形成不同，max_num_seqs 限制 | H2 | scheduler 日志 |
| Graph | replay/fallback 差异，bucket 覆盖不足 | H1 | graph hit rate |
| KV Cache | layout/block/paged attention 差异 | H4 | op summary copy 占比 |
| Kernel | attention/GEMM 性能差异 | H3 | op summary |
| Runtime | host overhead / kernel gap | H5 | timeline gap |
| NPU | util/HBM/AI Core 利用率 | H2, H5 | msprof / npu-smi |

---

## 4. Profile 归因路径

遇到性能问题时，按此路径从上到下排查：

```text
Workload 是否合理？
  ↓ 是
Scheduler batch 是否合理？
  ↓ 是
Graph 是否命中？fallback 是否多？
  ↓ 是
KV cache / memory 是否瓶颈？
  ↓ 是
Kernel（attention/GEMM）是否慢？
  ↓ 是
Chip（NPU/HBM/HCCL）是否打满或阻塞？
```

---

## 5. 硬件平台（Case01 实测环境）

Case01 benchmark 运行在 **Atlas 800I A2（32GB HCCS）+ 8×910B4** 上：

| 项目 | 值 |
|---|---|
| HBM | 32 GB / 卡，800 GB/s |
| 片间互联 | HCCS full-mesh |
| FP16 峰值算力 | 280 TFLOPS / 卡 |

详见 [`../03_ascend_platform/atlas_800i_a2_910b4.md`](../03_ascend_platform/atlas_800i_a2_910b4.md) 和 Case01 [`env.md`](../05_cases/case01_qwen3_8b_dense/env.md)。

---

## 6. 关键术语速查

| 术语 | 层 | 说明 |
|---|---|---|
| ATB | Backend | Ascend Transformer 加速后端 |
| ACL | CANN | NPU runtime 接口 |
| GE | CANN | Graph Engine，图编译执行 |
| TBE | Kernel | Tensor Boost Engine，设备侧 kernel |
| AICPU | Kernel | CPU 侧 fallback 算子 |
| HCCL | Communication | 多卡集合通信 |
| msprof | Tool | Ascend 性能 profile 工具 |

详细术语见 [`CONTEXT.md`](../CONTEXT.md) 第十节。
