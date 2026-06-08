# Ascend LLM Inference Expert — 仓库总纲

> **核心目标**：以 Ascend 平台大模型推理为主线，通过真实 Case 驱动，打穿框架机制、算子原理、芯片执行、性能 Profile，最终形成可迁移的大模型推理专家能力体系。

---

## 一、仓库结构

```
ascend-llm-inference-expert/
│
├── README.md                        ← 本文件，总纲入口
│
├── 00_blueprint/                    ← 蓝图与路线
│   ├── roadmap.md                   ← 能力路线图
│   ├── knowledge_map.md             ← 知识体系地图
│   └── problem_backlog.md           ← 问题 Backlog（持续更新）
│
├── 01_foundation/                   ← 基础概念层
│   ├── metrics.md                   ← 推理指标体系
│   ├── request_lifecycle.md         ← 请求生命周期
│   ├── workload_design.md           ← Workload 设计规范
│   └── ascend_stack_overview.md     ← Ascend 推理栈全景图
│
├── 02_framework/                    ← 推理框架机制层
│   ├── mindie/
│   │   ├── mechanism.md             ← MindIE 机制分析
│   │   ├── config_guide.md          ← 配置参数解析
│   │   └── batching_strategy.md     ← Batching 策略分析
│   └── ascend_vllm/
│       ├── call_chain.md            ← 请求调用链
│       ├── scheduler.md             ← Scheduler 机制
│       ├── kv_cache.md              ← KV Cache / Block Manager
│       ├── graph_capture.md         ← Graph Capture / Replay
│       ├── model_runner.md          ← Model Runner / Attention Backend
│       └── params_analysis.md       ← 关键参数影响分析
│
├── 03_ascend_platform/              ← Ascend 平台底层层
│   ├── cann_acl_ge_atb.md           ← CANN/ACL/GE/ATB 架构
│   ├── npu_execution_model.md       ← NPU 执行模型
│   ├── hccl_communication.md        ← HCCL 多卡通信
│   ├── aicpu_notes.md               ← AICPU fallback 分析
│   └── msprof_guide.md              ← msprof Profile 使用指南
│
├── 04_operators/                    ← 算子与模型结构层
│   ├── dense_llm_ops.md             ← Dense LLM 算子分解
│   ├── moe_ops.md                   ← MOE 算子分解
│   ├── vlm_ops.md                   ← VLM 算子分解
│   ├── attention_kernels.md         ← Attention Kernel 分析
│   ├── gemm_on_ascend.md            ← GEMM 在 Ascend 上的行为
│   └── quantization_ops.md          ← 量化算子分析
│
├── 05_cases/                        ← 主线 Case 层（核心）
│   │
│   ├── case01_qwen3_8b_dense/       ← 主线 Case：Dense 模型
│   │   ├── README.md                ← Case 概述与问题定义
│   │   ├── env.md                   ← 测试环境
│   │   ├── workload.md              ← Workload 定义
│   │   ├── results/                 ← 原始数据
│   │   │   ├── mindie_baseline.csv
│   │   │   ├── vllm_baseline.csv
│   │   │   └── vllm_cudagraph.csv
│   │   ├── analysis/
│   │   │   ├── phenomenon.md        ← 现象整理
│   │   │   ├── hypothesis.md        ← 假设树
│   │   │   ├── profile_c1.md        ← 并发1 Profile 分析
│   │   │   ├── profile_c8.md        ← 并发8 Profile 分析
│   │   │   ├── profile_c50.md       ← 并发50 Profile 分析
│   │   │   └── root_cause.md        ← 根因分析结论
│   │   ├── experiments/
│   │   │   ├── exp01_itl_supplement.md
│   │   │   ├── exp02_scheduler_log.md
│   │   │   ├── exp03_graph_hit_rate.md
│   │   │   ├── exp04_input_len_sweep.md
│   │   │   └── exp05_max_num_seqs_sweep.md
│   │   └── report.md                ← 最终分析报告
│   │
│   ├── case02_qwen3_a3b_moe/        ← MOE Case
│   │   ├── README.md
│   │   ├── analysis/
│   │   │   ├── low_concurrency_analysis.md
│   │   │   ├── expert_dispatch_analysis.md
│   │   │   └── hccl_analysis.md
│   │   └── report.md
│   │
│   ├── case03_vlm/                  ← 多模态 Case
│   │   ├── README.md
│   │   ├── analysis/
│   │   │   ├── vision_encoder_analysis.md
│   │   │   └── visual_tokens_impact.md
│   │   └── report.md
│   │
│   └── case04_ascend_vs_nv/         ← Ascend vs NV 对比
│       ├── README.md
│       ├── comparison_framework.md
│       └── report.md
│
├── 06_profile_library/              ← Profile 证据库
│   ├── timeline_patterns.md         ← Timeline 典型形态图集
│   ├── op_summary_patterns.md       ← Op Summary 典型模式
│   ├── npu_util_patterns.md         ← NPU 利用率模式
│   └── raw/                         ← 原始 Profile 文件
│
├── 07_optimization/                 ← 优化方法论层
│   ├── checklist.md                 ← 推理优化 Checklist
│   ├── scheduler_tuning.md          ← Scheduler 参数调优
│   ├── graph_bucket_tuning.md       ← Graph Bucket 调优
│   ├── kv_cache_tuning.md           ← KV Cache 调优
│   ├── parallel_strategy.md         ← 多卡并行策略
│   └── moe_tuning.md                ← MOE 专项优化
│
└── 08_templates/                    ← 模板层
    ├── problem_template.md          ← 问题分析模板
    ├── experiment_template.md       ← 实验设计模板
    ├── profile_template.md          ← Profile 分析模板
    ├── root_cause_template.md       ← 根因分析模板
    └── report_template.md           ← 报告模板
```

---

## 二、能力成长路线

> 不按时间周期，按**问题深度**递进。每一层都以 Ascend 真实 Case 为驱动。

```
Level 1：能看懂数据
─────────────────────────────────────────────
· 理解 Prefill/Decode/TTFT/ITL/E2E 的含义
· 能解释 MindIE vs Ascend vLLM 的基础差异
· 知道 workload 定义如何影响结论
· 产出：metrics.md + request_lifecycle.md

Level 2：能理解框架机制
─────────────────────────────────────────────
· 理解 Ascend vLLM Scheduler 如何形成 batch
· 理解 KV Cache Block Manager
· 理解 Graph Capture/Replay 机制
· 能解释 max_num_seqs / graph bucket 为什么影响性能
· 产出：scheduler.md + kv_cache.md + graph_capture.md

Level 3：能读懂 Profile
─────────────────────────────────────────────
· 能从 timeline 判断 NPU idle 原因
· 能从 op summary 定位 attention/GEMM/norm 占比
· 能识别 AICPU fallback / HCCL 异常 / graph fallback
· 产出：profile_c1/c8/c50.md + timeline_patterns.md

Level 4：能做根因分析
─────────────────────────────────────────────
· 能建立假设树
· 能设计最小验证实验
· 能把 profile 证据和框架机制对应
· 产出：hypothesis.md + root_cause.md

Level 5：能做系统优化
─────────────────────────────────────────────
· 能调 scheduler/graph/KV cache 参数并解释原因
· 能从 profile 驱动优化决策
· 能评估优化收益
· 产出：checklist.md + 各优化专题文档

Level 6：能扩展到 MOE/VLM/NV
─────────────────────────────────────────────
· 能解释 MOE 低并发为什么慢
· 能分析 VLM 多阶段推理瓶颈
· 能建立 Ascend vs NV 对比框架
· 产出：case02/case03/case04 报告
```

---

## 三、主线 Case 驱动逻辑

> 所有知识都从真实 Case 中生长出来，不做无根之学。

```
Case01 Qwen3-8B Dense（主线，最优先）
    ↓ 牵出
┌───────────────────────────────────────────────┐
│ Scheduler 机制    → 为什么 batch 这么形成      │
│ Graph Capture     → 为什么 bucket 影响 decode  │
│ KV Cache          → 为什么 decode 依赖它       │
│ Attention Kernel  → prefill/decode 差距来自哪  │
│ CANN/NPU Profile  → NPU util 为什么低          │
│ MindIE 机制       → 为什么比 vLLM 快           │
└───────────────────────────────────────────────┘
    ↓ 打通后扩展
Case02 MOE A3B      → 加入 Expert/HCCL/动态 shape
Case03 VLM          → 加入 Vision Encoder/Visual Tokens
Case04 Ascend vs NV → 加入平台差异维度
```

---

## 四、核心问题 Backlog

> 这是仓库的"发动机"，所有动作都服务于解决这些问题。

### P0：当前最高优先级

| # | 问题 | 对应能力 | 需要的证据 |
|---|---|---|---|
| Q01 | MindIE prefill 为什么全面优于 Ascend vLLM？ | 算子/图优化/CANN | op summary + timeline |
| Q02 | Ascend vLLM NPU util 为什么只有 23～30%？ | profile/runtime | timeline + kernel gap |
| Q03 | graph batch size 优化为什么有效？ | graph capture 机制 | graph hit rate + model runner log |
| Q04 | 优化后 vLLM 为什么仍落后 MindIE？ | 多层对比 | op summary + attention/GEMM 对比 |
| Q05 | MindIE decode TPS 为什么平台化在 ~127？ | 硬件/内存上限 | HBM bandwidth + profile |
| Q06 | 高并发 MindIE 延迟上升来自 queue 还是 decode step？ | ITL + scheduler | ITL 数据 + scheduler log |

### P1：框架机制层

| # | 问题 | 对应能力 |
|---|---|---|
| Q07 | max_num_seqs 从 8 到 128 具体改变了什么？ | Scheduler |
| Q08 | max_num_batched_tokens 对 prefill/TTFT 影响？ | Scheduler |
| Q09 | block_size 对 Ascend paged attention 有什么影响？ | KV Cache |
| Q10 | sampling 是否造成 host-device 同步？ | Model Runner |
| Q11 | AICPU fallback 是否存在？影响多大？ | CANN Profile |
| Q12 | prefill 差距来自 attention 还是 GEMM？ | 算子分析 |

### P2：扩展问题

| # | 问题 | 对应能力 |
|---|---|---|
| Q13 | A3B MOE 低并发为什么比 8B 差？ | MOE 机制 |
| Q14 | MOE graph capture 为什么更难？ | Graph + MOE |
| Q15 | HCCL/all-to-all 在 MOE 中占比多少？ | HCCL 分析 |
| Q16 | 多模态 visual tokens 如何影响 TTFT？ | VLM 机制 |
| Q17 | Ascend vs NV 差异在框架还是算子还是芯片？ | 平台对比 |

---

## 五、每次分析的标准模板

> 遇到任何问题，都用这个结构打穿，不靠感觉下结论。

```markdown
## 问题：xxx

### 现象
数据是什么？

### 机制假设
- Scheduler 层：
- Graph 层：
- KV Cache 层：
- Kernel/算子层：
- Runtime/CANN 层：
- 硬件/内存层：

### 需要的证据
- [ ] 日志
- [ ] Profile
- [ ] 源码
- [ ] 实验

### 最小验证动作
只做最小动作，不乱扫。

### 结论
- 已证实：
- 仍是假设：

### 可迁移规则
下次遇到类似问题如何判断？
```

---

## 六、Profile 分析标准流程

> 每份 Profile 都按这 5 步看，不乱找。

```
Step 1：看总体 NPU active/idle 比例
    → 判断是否存在大量空等

Step 2：看 Timeline 形态
    → 是否连续 kernel？是否有大 gap？
    → gap 在 host 侧还是 device 侧？

Step 3：看 Top Op Summary
    → attention / matmul / norm / copy / AICPU / HCCL
    → 哪类占比异常？

Step 4：看 Graph Replay/Fallback
    → decode 是否命中 graph？
    → fallback 次数是否高？

Step 5：对比 MindIE vs vLLM
    → 同一并发点，哪层差异最大？
```

---

## 七、优化决策框架

> 看到性能问题，按这 6 层定位，不跳步。

```
Workload 层   → input/output/concurrency 是否合理定义？
    ↓
Scheduler 层  → batch 是否形成合理？排队是否严重？
    ↓
Graph 层      → graph 是否命中？fallback 是否多？
    ↓
Memory 层     → KV cache/HBM/block 是否瓶颈？
    ↓
Kernel 层     → attention/GEMM/norm 是否慢？
    ↓
Chip 层       → NPU/Cube/HBM/HCCL 是否打满或阻塞？
```

---

## 八、仓库使用原则

1. **问题驱动**：每个文档都围绕一个具体问题，不写教科书。
2. **证据优先**：没有 profile/日志/实验证据，不下最终结论。
3. **Case 主线**：所有知识都挂在 Case 上，不做孤立学习。
4. **AI 辅助**：用 AI 快速读源码、压缩背景、生成假设，自己负责验证和判断。
5. **持续沉淀**：每次分析后更新 checklist 和可迁移规则。
6. **不要本末倒置**：实验是手段，能力成长是目标。