# CONTEXT.md — Ascend LLM Inference Expert 仓库 AI 协作文档

> **用途**：每次开启新的 AI 对话时，将本文档作为上下文提供给 AI。  
> **维护**：随仓库进展持续更新，是仓库的"活文档"。  
> **版本**：v0.1 | 2026-06-05

---

## 一、这个仓库是什么

这是一个**大模型推理专家成长仓库**，围绕 **Ascend 平台大模型推理**展开，目标是通过真实 Case 驱动，系统性地打穿推理框架机制、算子原理、芯片执行、性能 Profile，最终形成可迁移的大模型推理专家能力体系。

**不是**：论文复现仓库、教程仓库、benchmark 跑分仓库。  
**是**：以真实性能问题为驱动，边实操边沉淀的专家成长仓库。

---

## 二、仓库所有者背景

- 当前角色：大模型推理方向工程师/研究员
- 主要工作平台：**Ascend NPU（华为昇腾）**
- 主要框架：**MindIE**、**Ascend vLLM**
- 对比平台：NVIDIA GPU + vLLM
- 目标：成为大模型推理专家，能从模型结构、推理框架、算子、芯片、Profile 多层面解释和优化推理性能

---

## 三、核心目标：专家能力定义

仓库所有者希望最终具备以下 6 类专家能力：

| 能力 | 具体表现 |
|---|---|
| **现象解释** | 看到性能数据，能从 scheduler/graph/kernel/chip 多层解释原因 |
| **Profile 分析** | 能从 timeline/op summary/HCCL trace 定位瓶颈 |
| **框架机制** | 能说清请求调度、KV cache、graph capture、decode loop 机制 |
| **算子理解** | 能解释 attention/GEMM/MOE dispatch 为什么快/慢 |
| **芯片理解** | 能联系 NPU 执行模型解释性能现象 |
| **优化闭环** | 能提假设 → 设计实验 → 收集证据 → 验证 → 沉淀规则 |

---

## 四、仓库结构

```
ascend-llm-inference-expert/
│
├── CONTEXT.md                       ← 本文件，AI 协作上下文
├── README.md                        ← 仓库总纲入口
│
├── 00_blueprint/                    ← 蓝图与路线
│   ├── roadmap.md
│   ├── knowledge_map.md
│   └── problem_backlog.md           ← 问题 Backlog（持续更新）
│
├── 01_foundation/                   ← 基础概念
│   ├── metrics.md
│   ├── request_lifecycle.md
│   ├── workload_design.md
│   └── ascend_stack_overview.md
│
├── 02_framework/                    ← 推理框架机制
│   ├── mindie/
│   │   ├── mechanism.md
│   │   ├── config_guide.md
│   │   └── batching_strategy.md
│   └── ascend_vllm/
│       ├── call_chain.md
│       ├── scheduler.md
│       ├── kv_cache.md
│       ├── graph_capture.md
│       ├── model_runner.md
│       └── params_analysis.md
│
├── 03_ascend_platform/              ← Ascend 平台底层
│   ├── cann_acl_ge_atb.md
│   ├── npu_execution_model.md
│   ├── hccl_communication.md
│   ├── aicpu_notes.md
│   └── msprof_guide.md
│
├── 04_operators/                    ← 算子与模型结构
│   ├── dense_llm_ops.md
│   ├── moe_ops.md
│   ├── vlm_ops.md
│   ├── attention_kernels.md
│   ├── gemm_on_ascend.md
│   └── quantization_ops.md
│
├── 05_cases/                        ← 主线 Case（核心驱动）
│   ├── case01_qwen3_8b_dense/       ← 当前主线
│   ├── case02_qwen3_a3b_moe/
│   ├── case03_vlm/
│   └── case04_ascend_vs_nv/
│
├── 06_profile_library/              ← Profile 证据库
│   ├── timeline_patterns.md
│   ├── op_summary_patterns.md
│   └── raw/
│
├── 07_optimization/                 ← 优化方法论
│   ├── checklist.md
│   ├── scheduler_tuning.md
│   ├── graph_bucket_tuning.md
│   ├── kv_cache_tuning.md
│   ├── parallel_strategy.md
│   └── moe_tuning.md
│
├── 08_templates/                    ← 标准模板
│   ├── problem_template.md
│   ├── experiment_template.md
│   ├── profile_template.md
│   ├── root_cause_template.md
│   └── report_template.md
│
└── src/                             ← 源码子仓库（只读参考）
    ├── vllm/                        ← vLLM 官方源码
    ├── ascend-vllm/                 ← Ascend vLLM 适配源码
    └── mindie-llm/                  ← MindIE 源码（如有）
```

---

## 五、源码仓库说明

仓库下 `src/` 目录包含以下源码，供分析参考：

| 子仓库 | 用途 | 版本（部署） |
|---|---|---|
| `src/vllm/` | vLLM 调度 / KV / cudagraph dispatcher | 0.18.0+empty |
| `src/vllm-ascend/` | Ascend NPU graph（ACL）、model runner | 0.18.0rc1 |
| `src/mindie-llm/` | MindIE（如有） | 待放入 |

阅读顺序见 [`src/README.md`](src/README.md)。

**AI 使用源码的方式**：
- 当需要分析某个机制时，直接引用 `src/` 下对应文件路径
- 以问题为导向读源码，不做全量解释
- 重点追 5 条主线：Request Lifecycle / Scheduler / KV Cache / Model Runner / Graph Capture

---

## 六、当前主线 Case：Qwen3-8B on Ascend

### 6.1 测试环境

| 项目 | 值 |
|---|---|
| 模型 | Qwen3-8B |
| 模型类型 | Dense |
| 平台 | Atlas 800I A2（32GB HCCS），8×910B4 |
| HBM | 32 GB / 卡，800 GB/s |
| Workload | i20-o10（xperf random input=20, output=10；实测 mean_input_tokens≈32） |

**xperf 测试 ID（原始数据在 `05_cases/case01_qwen3_8b_dense/results/xperf-results/`）**

| test_id | 引擎 |
|---|---|
| xperf_qwen3-8b_20260605_112524 | MindIE baseline |
| xperf_qwen3-8b_20260605_113621 | vLLM：无 compilation-config，max-num-seqs=8 |
| xperf_qwen3-8b_20260605_121746 | vLLM：+13-bucket cudagraph，max-num-seqs=8 |
| xperf_qwen3-8b_20260605_141724 | vLLM：同上 cudagraph，max-num-seqs=128 |

配置真值：[`05_cases/case01_qwen3_8b_dense/env.md`](05_cases/case01_qwen3_8b_dense/env.md)

> 指标汇总以 [`05_cases/case01_qwen3_8b_dense/results/raw_results.md`](05_cases/case01_qwen3_8b_dense/results/raw_results.md) 为准。

### 6.2 核心性能数据

#### NPU 利用率
| 框架 | NPU 利用率 |
|---|---|
| MindIE | 42～64% |
| Ascend vLLM | 23～30% |

#### Prefill 吞吐量（tokens/s）

| 并发 | MindIE | vLLM 原版 | vLLM cudagraph |
|---:|---:|---:|---:|
| 1 | 86.87 | 36.87 | 49.51 |
| 2 | 201.51 | 68.54 | 92.01 |
| 4 | 388.23 | 143.84 | 179.13 |
| 8 | 407.70 | 278.82 | 318.88 |
| 12 | 408.30 | 376.77 | 334.78 |
| 16 | 408.07 | 370.16 | 353.42 |
| 24 | 410.43 | 337.42 | 362.53 |
| 32 | 403.22 | 274.90 | 350.06 |
| 50 | 402.78 | 275.25 | 348.58 |
| 100 | 397.94 | 286.11 | 349.01 |

#### Decode 吞吐量（tokens/s）

| 并发 | MindIE | vLLM 原版 | vLLM cudagraph |
|---:|---:|---:|---:|
| 1 | 27.04 | 11.48 | 15.41 |
| 2 | 62.72 | 21.33 | 28.64 |
| 4 | 120.83 | 44.77 | 55.75 |
| 8 | 126.89 | 86.78 | 99.25 |
| 12 | 127.08 | 117.26 | 104.19 |
| 16 | 127.01 | 115.21 | 110.00 |
| 24 | 127.74 | 105.02 | 112.83 |
| 32 | 125.50 | 85.56 | 108.95 |
| 50 | 125.36 | 85.67 | 108.49 |
| 100 | 123.85 | 89.05 | 108.63 |

#### TTFT 平均（s）

| 并发 | MindIE | vLLM 原版 | vLLM cudagraph |
|---:|---:|---:|---:|
| 1 | 0.0579 | 0.1997 | 0.1630 |
| 4 | 0.0568 | 0.2875 | 0.2449 |
| 8 | 0.0739 | 0.3046 | 0.2498 |
| 16 | 0.0809 | 0.7665 | 0.8125 |
| 32 | 0.1267 | 2.4952 | 1.9810 |
| 50 | 0.3562 | 3.7909 | 2.9225 |
| 100 | 2.3420 | 5.3294 | 4.4146 |

#### 端到端延迟平均（s）

| 并发 | MindIE | vLLM 原版 | vLLM cudagraph |
|---:|---:|---:|---:|
| 1 | 0.3169 | 0.8210 | 0.5962 |
| 4 | 0.3282 | 0.8911 | 0.7151 |
| 8 | 0.6209 | 0.8812 | 0.7686 |
| 16 | 1.2165 | 1.2608 | 1.3466 |
| 32 | 2.4401 | 3.1869 | 2.5164 |
| 50 | 3.8517 | 4.4853 | 3.4671 |
| 100 | 5.8910 | 5.9800 | 4.9414 |

### 6.3 已观察到的关键现象

1. **MindIE Prefill 全面领先**：所有并发下 Prefill TPS 均显著高于 Ascend vLLM
2. **MindIE Decode 吞吐领先**：Decode TPS 在所有并发下均优于 Ascend vLLM
3. **MindIE Decode TPS 平台化**：并发 8 后 MindIE decode TPS 稳定在 ~127 tokens/s
4. **MindIE 高并发延迟上升**：并发 8 后 MindIE E2E/TTFT 快速上升，说明 batching 策略偏向吞吐
5. **vLLM NPU 利用率显著偏低**：23～30% vs MindIE 42～64%
6. **cudagraph 优化有效**：调整 graph batch size bucket 后 vLLM 有明显提升，但仍落后 MindIE
7. **vLLM 高并发 TTFT 恶化严重**：并发 32 时 vLLM 原版 TTFT 达 2.49s，MindIE 只有 0.13s

### 6.4 当前根因假设树（待验证）

```
MindIE 优于 Ascend vLLM
├── Scheduler 层
│   ├── MindIE batching 策略更激进，batch 更大
│   └── vLLM max_num_seqs 限制 decode batch
├── Graph 层
│   ├── vLLM graph bucket 覆盖不足，fallback eager 多
│   └── MindIE graph 覆盖更完整
├── Kernel/算子层
│   ├── MindIE attention kernel 更优化
│   ├── MindIE GEMM kernel 更接近 Ascend 最优路径
│   └── vLLM 存在 AICPU fallback
├── Runtime 层
│   ├── vLLM host 调度 overhead 更大
│   └── vLLM kernel 间 gap 更大
└── KV Cache 层
    ├── MindIE KV layout 更适合 Ascend kernel
    └── vLLM paged attention 在 Ascend 上未充分优化
```

### 6.5 当前缺失的关键证据

- [x] ITL / TPOT（xperf `summary_metrics.json` 已导出）
- [ ] vLLM scheduler 实际 batch size 日志
- [ ] vLLM graph replay / fallback 统计
- [ ] msprof timeline（C=1, C=8, C=50）
- [ ] op summary 对比（MindIE vs vLLM）
- [ ] HBM bandwidth 利用率
- [ ] AICPU op 情况

---

## 七、其他 Case 概览

### Case02：Qwen3-35B A3B MOE

**核心问题**：为什么低并发时 A3B prefill 和 decode 均比 Qwen3-8B 差？

**初始假设**：
- MOE expert GEMM 在低 token 数下效率极低
- router/topk/dispatch 固定开销占比高
- all-to-all/HCCL 通信无法被计算掩盖
- dynamic shape 影响 graph capture
- 多卡同步开销

**参考数据**：
- 测试 ID：xperf_qwen3.6-35b-a3b-w8a8_20260604_135307
- 对比链接：http://xperf.brainpp.cn/metrics?test_id=xperf_qwen3-8b_20260605_112524,xperf_qwen3.6-35b-a3b-w8a8_20260604_135307

**状态**：待展开，优先级低于 Case01

---

### Case03：多模态 VLM

**核心问题**：Vision encoder / projector / visual tokens 如何影响推理性能？

**状态**：规划中

---

### Case04：Ascend vs NV 对比

**核心问题**：同模型同 workload 下，Ascend 和 NV 的差异来自框架、算子还是芯片？

**状态**：规划中

---

## 八、Ascend 推理栈概览

```
Client / xperf benchmark
      ↓
MindIE  /  Ascend vLLM
      ↓
Scheduler / Engine / KV Cache Manager
      ↓
Model Runner / Graph Runner
      ↓
ATB (Transformer Acceleration Backend)
torch-npu / Custom Ascend Backend
      ↓
CANN Runtime / ACL / GE (Graph Engine)
      ↓
TBE Kernel / AICPU / HCCL
      ↓
Ascend NPU Hardware
(AI Core / Cube / Vector / HBM)
```

---

## 九、给 AI 的协作指导

### 9.1 工作方式

- **问题驱动**：每次对话都围绕一个具体问题展开，不做泛泛讲解
- **证据优先**：没有 profile/日志/实验证据，不下最终结论，只提假设
- **Ascend 优先**：所有分析优先结合 Ascend 平台特性，不要只讲通用 vLLM 知识
- **源码精准**：读源码时直接引用 `src/` 下文件，以问题为导向，不做全量解释
- **沉淀导向**：每次分析结束后，帮助整理可以写入仓库文档的内容

### 9.2 AI 应该做什么

1. **源码导航**：定位到 `src/vllm-ascend/`（Ascend）或 `src/vllm/` 的具体文件和函数（见 `src/README.md`）
2. **假设生成**：基于现象生成结构化假设树，标注每个假设需要的证据
3. **Profile 归因**：帮助解读 timeline/op summary/kernel 信息，归类到框架/算子/芯片层
4. **实验设计**：为每个假设设计最小验证实验，不做无目的的参数扫描
5. **文档生成**：帮助生成符合仓库结构的 markdown 文档
6. **知识压缩**：把复杂背景（CANN/ATB/GE/HCCL）压缩成和 LLM 推理直接相关的要点

### 9.3 AI 不应该做什么

- 不要脱离 Ascend 平台做纯理论讲解
- 不要在没有证据时给出确定性结论
- 不要建议做大量无目的实验
- 不要把学习节奏按"第几周"划分（AI 辅助下学习效率更高）
- 不要把实验/profile 当目的，它们只是获取证据的手段

### 9.4 对话上下文恢复方式

每次新对话时，提供以下信息：

```
1. 贴入本 CONTEXT.md 文件内容
2. 说明当前在处理哪个 Case（如 Case01）
3. 说明当前在解决哪个具体问题（如 Q01/Q03）
4. 提供本次对话的新数据/日志/profile（如有）
5. 说明本次对话的目标产出（如：生成 hypothesis.md / 分析 op summary）
```

---

## 十、关键术语表

| 术语 | 含义 |
|---|---|
| Prefill | 处理 prompt 的阶段，大矩阵计算为主 |
| Decode | 逐 token 生成阶段，小 batch、KV cache 访存敏感 |
| TTFT | Time to First Token，首 token 延迟 |
| ITL | Inter-Token Latency，token 间隔延迟 |
| E2E | 端到端延迟 |
| TPS | Tokens per Second，吞吐量 |
| KV Cache | Key-Value Cache，decode 阶段历史注意力缓存 |
| PagedAttention | vLLM 的分页 KV cache 管理机制 |
| Graph Capture | 将模型执行图静态化以减少 launch overhead |
| Graph Replay | 复用已 capture 的图执行 |
| Bucket | 静态 shape 的 batch size 分组 |
| AICPU | Ascend 上 CPU 侧执行的算子，通常是 fallback |
| ATB | Ascend Transformer Backend，华为 Transformer 加速后端 |
| CANN | Compute Architecture for Neural Networks，Ascend 计算软件栈 |
| ACL | Ascend Computing Language，NPU runtime 接口 |
| GE | Graph Engine，Ascend 图执行引擎 |
| HCCL | Huawei Collective Communication Library，多卡通信库 |
| msprof | Ascend 性能 profile 工具 |
| MindIE | 华为官方大模型推理引擎 |
| Ascend vLLM | vLLM 在 Ascend 平台的适配版本 |
| xperf | 内部 benchmark 工具 |
| MOE | Mixture of Experts，稀疏专家模型 |
| GQA | Grouped Query Attention，减少 KV head 数 |
| TP | Tensor Parallel |
| EP | Expert Parallel |
| PP | Pipeline Parallel |

---

## 十一、当前 Problem Backlog

### P0：立即要解决

| ID | 问题 | 所在 Case | 需要的证据 |
|---|---|---|---|
| Q01 | MindIE prefill 为什么全面优于 Ascend vLLM？ | Case01 | op summary + timeline |
| Q02 | Ascend vLLM NPU util 为什么只有 23～30%？ | Case01 | timeline + kernel gap |
| Q03 | graph batch size 优化为什么有效？ | Case01 | graph hit rate + model runner log |
| Q04 | 优化后 vLLM 为什么仍落后 MindIE？ | Case01 | op summary + attention/GEMM 对比 |
| Q05 | MindIE decode TPS 为什么平台化在 ~127？ | Case01 | HBM bandwidth + profile |
| Q06 | 高并发 MindIE TPOT/E2E 上升来自 queue 还是 decode step？ | Case01 | TPOT 已有；scheduler log 待补 |
| Q07 | max_num_seqs=128（141724）改变了什么？ | Case01 | 部署配置 diff + scheduler 日志 |

### P1：Case01 深入

| ID | 问题 | 需要的证据 |
|---|---|---|
| Q07 | max_num_seqs 从 8 到 128 具体改变了什么？ | scheduler 日志 |
| Q08 | max_num_batched_tokens 对 prefill/TTFT 影响？ | 参数扫描 |
| Q09 | block_size 对 Ascend paged attention 有什么影响？ | KV cache 分析 |
| Q10 | sampling 是否造成 host-device 同步？ | timeline |
| Q11 | AICPU fallback 是否存在？影响多大？ | msprof |
| Q12 | prefill 差距来自 attention 还是 GEMM？ | op summary |

### P2：扩展 Case

| ID | 问题 | 所在 Case |
|---|---|---|
| Q13 | A3B MOE 低并发为什么比 8B 差？ | Case02 |
| Q14 | MOE graph capture 为什么更难？ | Case02 |
| Q15 | HCCL/all-to-all 在 MOE 中占比多少？ | Case02 |
| Q16 | 多模态 visual tokens 如何影响 TTFT？ | Case03 |
| Q17 | Ascend vs NV 差异在框架还是算子还是芯片？ | Case04 |

---

## 十二、版本历史

| 版本 | 日期 | 变更内容 |
|---|---|---|
| v0.1 | 2026-06-05 | 初始版本，建立仓库总纲和 Case01 基础数据 |

---

*本文档由仓库所有者与 AI 共同维护，每次重要进展后更新。*