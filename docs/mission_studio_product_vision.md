# Mission Studio：产品愿景、形态设计与商业模式

> **文档性质**：产品战略与构思总纲，整合此前关于 AI 教育、技术 Lab、Trace、商业化及「通用平台」方向的讨论。  
> **关联资产**：本仓库的 Lab 脚本、trace 插桩、annotated 文档是 **Pack v1（LLM 推理工程）** 的素材，不是产品终态。  
> **读者**：创始团队、产品、教研、潜在 B2B 客户（Engine / 培训负责人）。

---

## 0. 一句话

我们做 **复杂能力的练习操作系统**：**Mission（做）+ Studio（环境）+ Flight Recorder（看过程）+ Layer Map（连层级）+ Coach（基于过程提问）**。

第一个内容包是 **LLM 推理工程**（最难、差异化最强）；平台原语可复用到数学、工程思维、商业决策等「**过程比答案更重要**」的领域。

---

## 1. 我们从哪里来：问题与背景

### 1.1 公司内 Engine 团队的现实问题（B2B 土壤）

来自 [`handbook/01.md`](../handbook/01.md) 的归纳，也是第一个 Content Pack 的企业付费逻辑：

| 痛点 | 业务侧表现 | 教学/产品可承接什么 |
|---|---|---|
| **环境不一致** | 同命令不同机器结果不同 | 标准 Studio 镜像，零搭建 |
| **性能不可复现** | 「为什么比你们测的慢」 | 固定 workload + 可对比 Flight Recorder |
| **参数误调** | max_num_seqs、graph 等背锅 | Mission 里「改一个旋钮 → 看 trace 变化」 |
| **只会用不会解释** | 能起服务，读不懂 log | Layer Map：数学层 ↔ 框架层 |
| **规模化协作难** | 20 人团队水平参差 | Path + checkpoint，可验证进阶 |

Engine 团队卖的不是「帮起服务」，而是 **可复现、可观测、可讲清楚**。教育产品是这一能力的 **外溢与产品化**。

### 1.2 学习侧的真实痛点（C 端与内训共性）

我们在 [`transformer.lab.log`](../scripts/inference_trace/transformer.lab.log) + [`transformer.lab.annotated.md`](../scripts/inference_trace/transformer.lab.annotated.md) 上做的实验，暴露了**当前教学形态的极限**：

| 形态 | 优点 | 为什么「根本很难看懂」 |
|---|---|---|
| 原始 log | 真实、可 grep | 无结构、无层次、warmup 噪音淹没信号 |
| 长篇 annotated.md | 信息全、可检索 | **阅读负担 ≈ 读论文**；shape/矩阵/static 文本 |
| 脚本内 `teach()` | 与运行同步 | 仍绑定终端，无法「指着图问」 |
| 源码 + 深潜文档 | 专家友好 | 新手不知从何看起，无法验证「真懂」 |

**核心结论**：  
对复杂系统（Transformer、vLLM scheduler、Ascend graph），**纯文本 log + 长文注解不是终端产品形态**，而是 **Flight Recorder 的 raw export**。用户需要的是 **可视化、交互、可提问、可验证** 的理解路径。

### 1.3 已验证的教学资产（不应丢弃）

本仓库已具备 Pack v1 的「内核」：

```text
模型层    run_transformer_lab.py     Q/K/V、softmax、KV cache
框架层    INFERENCE_TRACE            scheduler、kv_alloc、aclgraph
对照层    annotated / 两层对照表      建立映射
白盒层    vLLM / vLLM-Ascend 插桩    生产级证据
路径层    Day1→4、Case01              Curriculum 骨架
```

这些工作的价值 = **第一个垂直里 Flight Recorder 的 schema + Expert Reference Path + Mission 题库**。  
问题不是「写更多 annotated」，而是 **换交付形态**。

---

## 2. 产品洞察：Trace 不是护城河，什么是

### 2.1 Trace / log 在产品中的正确定位

| 误解 | 正确定位 |
|---|---|
| 「我们的核心是 INFERENCE_TRACE」 | Trace 是 **技术域 Flight Recorder v1 的序列化格式** |
| 「做完推理课再做数学要重做」 | 抽象 **Step / Artifact / Checkpoint**，换 metadata |
| 「annotated.md 就是产品内容」 | annotated 是 **Expert Reference**，需 UI 呈现 + 切片 |

**Flight Recorder（过程记录仪）** 要记录的是：

> 学习者在 Mission 中 **做了什么、产生了什么证据、卡在哪一步**——不只是对错。

| 领域 | 记录什么 | UI 上像什么 |
|---|---|---|
| LLM 推理 | phase、shape、参数、log 片段 | 请求时间线 + tensor 条 |
| 数学 | 推导步骤、用到的定理 | 推导链 + 图形 |
| CEO 案例 | 读了什么、排除了什么选项 | 决策树 + 权衡表 |

### 2.2 四个通用原语（平台语言）

对内统一用这四个词，对外按 Pack 翻译。

#### Mission（任务单元）

不是「一节课」，而是：**预置环境里、有明确产出与验收标准的一次练习**。

```text
Brief（情境与目标）
  → Studio 内操作（跑 lab / 改参 / 答题）
  → Artifact（log、截图、简答）
  → 与 Expert Reference 对照
  → Checkpoint（过 / 未过 / 部分）
  → 解锁下一 Mission
```

本仓库示例 Mission：

- M1：跑 `transformer_lab`，说出 `prompt_len` 为何是 12 不是 7  
- M2：对照 Layer0 / Layer35 的 softmax 矩阵，各写一句「浅层 vs 深层」  
- M3：开 `INFERENCE_TRACE`，在一条真实请求里标出 prefill 与 decode 的 phase  

#### Studio（练习环境）

**学习者不搭环境**，在受控世界里动手。

- 技术：容器 + Qwen3-8B + trace 开关 + 脚本  
- 数学（未来）：草稿 + 几何 + 符号计算  
- CEO（未来）：案例沙盘 + 结构化数据表  

商业模式锚点：**课时费含 Studio 时长**（与 DataCamp / 云实验一致）。

#### Flight Recorder（过程记录仪）

把 Studio 里的操作变成 **可回放、可对比、可被 Coach 引用的结构化时间线**。

技术 v1 字段示例（可演进为 JSON schema）：

```yaml
step_id: 7
layer: foundation | application | synthesis
action_type: run | edit_param | answer | inspect
artifact_type: log | tensor_summary | mcq
metadata:
  phase: prefill
  shapes: { Q: [1,32,12,128], scores: [1,32,12,12] }
checkpoint: pass | fail | partial
```

**产品必须做的**：解析 `transformer.lab.log` / `INFERENCE_TRACE` → 上表 → **UI**，而不是再写一篇 500 行 md。

#### Layer Map（多层理解地图）

同一现象，在不同抽象层各解释一遍，并 **显式连线**。

```text
现象：decode 变慢
  ├─ 模型层：Q 长 1，K 历史变长 → attention 读带宽
  ├─ 框架层：uniform_decode batch、KV block 读
  └─ 业务层：TPOT、P99 SLA
```

UI：**可切换层级的单页**，不是三份独立文档。  
[`transformer.lab.annotated.md`](../scripts/inference_trace/transformer.lab.annotated.md) 的内容应拆成 Layer Map 的 **卡片**，按 Mission 进度露出。

#### Coach（AI 辅导 — 有边界）

**不是** 通用 ChatGPT，而是 **Socratic Lab Tutor**：

- 上下文 = 当前 Mission + 用户 Flight Recorder + Expert diff + 所在 Path  
- 行为 = **提问、指出矛盾、要求预测**；默认不给裸答案  
- 扩展提问 = 在 **允许的知识图谱** 内深挖（见 §4.3）

---

## 3. 为什么 annotated 讲解「难懂」— 对产品设计的要求

### 3.1 认知负荷分析（以本次 lab 为例）

用户在 Section 4 同时面对：

- 数字：`K(1, 8, 12, 128)`  
- 矩阵：12×12 softmax（12 行数字）  
- 概念：GQA、causal mask、RoPE（文中解释）  
- 对照：Layer 0 vs 35 行为差异  

**工作记忆瓶颈**：人无法同时在脑子里 hold「四维 tensor 含义」和「矩阵每一列对应哪个 token」。  
长文 md 把 **所有层次一次性堆叠**，违反「渐进披露」原则。

### 3.2 产品应替代的讲解模式

| 模式 | 适用 | 本仓库对应 | 产品化形态 |
|---|---|---|---|
| **渐进披露** | 先 1 个 token，再 12 个 | Section 1→5 顺序 | Mission 门禁，一次只开一个面板 |
| **可视化** | shape、时间线、热力图 | softmax 数字表 | Attention 热力图；phase 甘特图 |
| **可交互** | 改参即时反馈 | 改 `PROMPT` / `NUM_DECODE_STEPS` | 滑块 + 重跑 + diff 高亮 |
| **对照** | 两层/两层专家 | annotated vs 用户 log | 左右分屏 sync scroll |
| **验证** | 真懂 vs 看过 | 附录自测题 | 自动 grader + 必选 checkpoint |
| **对话** | 「为什么 q[7] 那行怪」 | 无（靠人问人） | Coach 指着 **用户矩阵第 7 行** 发问 |

### 3.3 最小可视化 MVP（技术 Pack）

不必先做万能白板，优先 **三类视图**：

```text
┌─────────────────────────────────────────────────────────┐
│  A. Request / Session Timeline（框架 trace）              │
│     tokenize ●━━ prefill ━━ decode ● decode ●           │
│     点击 phase → 文档卡片 + 源码锚点                     │
├─────────────────────────────────────────────────────────┤
│  B. Tensor & Attention Panel（模型 lab）                │
│     prefill: [12×12 热力图]  decode: [1×L 条形图]        │
│     维度的中文标签：batch / heads / seq / head_dim       │
├─────────────────────────────────────────────────────────┤
│  C. Layer Map（对照）                                    │
│     左：Attention 公式   右：kv_alloc block_ids         │
│     中间：连线「数学 seq_len = cache 第 3 维」           │
└─────────────────────────────────────────────────────────┘
```

**annotated.md 的新角色**：生成 Layer Map 卡片的 **源稿** + Coach 的 **RAG 语料**，而不是直接给用户 PDF 式阅读。

---

## 4. 用户扩展提问 — 对产品形态的影响

### 4.1 提问类型分类

| 类型 | 示例 | 产品需求 |
|---|---|---|
| **Mission 内澄清** | 「prompt_len 12 里 template 占几个？」 | Coach 读当前 Mission + Expert Path，**应支持** |
| **跑输结果解释** | 「我 decode 的 K 是 13 你为什么 14？」 | Coach 读 **用户 Flight Recorder diff**，**应支持** |
| **横向延伸** | 「和 FlashAttention 什么关系？」 | 需 **知识图谱 / 可选 Deep Dive 节点**，**可控开放** |
| **跳出课程** | 「帮我写生产配置 yaml」 | **应引导回 Mission** 或标记为 Pro 专家咨询 |
| **跨 Pack** | 「用微积分解释 softmax」 | Layer Map **跨域链接**，远期功能 |

### 4.2 Coach 产品设计原则

1. **Anchored**：默认只引用当前 Session 的证据，不 hallucinate 用户没跑出的数字。  
2. **Socratic**：优先问「你预测 shape 是什么」再给反馈。  
3. **Scoped**：每个 Mission 声明 `allowed_topics[]`；超范围礼貌拒绝并推荐 Mission。  
4. **Inspectable**：每条 Coach 回复可展开「依据哪一行 log / 哪张图」。  
5. **Human escalation**：B2B 可转真人助教（Engine 团队溢价服务）。

### 4.3 扩展提问对架构的要求

```text
                    ┌──────────────┐
  用户提问 ────────►│ Coach Router │
                    └──────┬───────┘
           ┌───────────────┼───────────────┐
           ▼               ▼               ▼
    Session Context   Mission KB      Pack Graph
    (Flight Recorder) (Expert Path)   (概念 prerequisite)
```

- **Session Context**：必须从 Recorder 拉取，不能只靠 chat history。  
- **Mission KB**：annotated.md、guide、源码索引 → 切片向量库，**按 Mission 过滤**。  
- **Pack Graph**：概念节点（Tokenizer、GQA、Paged KV）带 prerequisite，支持「我想先学 X」推荐 Path。

**对现在文档工作的影响**：写 annotated 时加 **稳定锚点 ID**（如 `[FR:tokenizer:chat_template]`），便于 UI 与 Coach 引用。

### 4.4 多线学习（Path）与提问的关系

用户可能：

- 只做 Track A（模型数学）却问框架调度 → Coach 建议「完成 M8 解锁 Track B」  
- 跳过 Track A 直接 trace → 门禁提示缺 prerequisite，**允许强制跳过但标记风险**

Path 不是营销列表，是 **Coach 与推荐系统的约束图**。

---

## 5. 产品形态：Mission Studio 信息架构

### 5.1 学员主界面（长期稳定）

```text
┌──────────────────────────────────────────────────────────────┐
│ Path：Track A · Mission 2/12          [层切换: 模型|框架|芯片] │
├──────────────┬──────────────────────────┬────────────────────┤
│ Brief        │ Studio                   │ Flight Recorder    │
│ · 目标       │ · 终端 / Jupyter         │ · 时间线           │
│ · 成功标准   │ · 参数面板（PROMPT 等）   │ · 热力图 / shape   │
│ · 预计时长   │ · [运行] [提交 checkpoint]│ · 与专家路径 diff  │
├──────────────┴──────────────────────────┴────────────────────┤
│ Coach：基于本次运行的提问区（显示当前依据的 log 行号）          │
└──────────────────────────────────────────────────────────────┘
```

**白板**：仅用于直播答疑、架构串讲、小组讨论 — **辅模块**，非日常主路径。

### 5.2 教研 / 专家界面

- Mission 编辑器：Brief + 验收 rubric + 专家 Recorder 录制  
- Studio 模板：Docker / 云镜像声明  
- Layer Map 卡片编辑：从 markdown 导入 + 手动绑 Flight Recorder 字段  

### 5.3 与现有 repo 的映射

| 现有资产 | 平台组件 | 产品化下一步 |
|---|---|---|
| `run_transformer_lab.py` | Studio 内置 Mission 运行时 | 参数面板化，输出写入 Recorder |
| `INFERENCE_TRACE` | Flight Recorder schema（framework） | 解析器 → Timeline UI |
| `transformer.lab.log` | 用户 Artifact 样例 | 热力图生成器输入 |
| `transformer.lab.annotated.md` | Expert Reference + Coach KB | 切卡片 + 锚点 ID |
| `infernce_trace.annotated.log` | 框架层 Expert Reference | 同步 Timeline |
| `docs/deep_dive_*.md` | Deep Dive 可选阅读 | Pack Graph 叶子节点 |
| `05_cases/case01_*` | Capstone Mission | 性能归因 Mission 链 |
| `handbook/01.md` | B2B 价值主张 / 企业版文案 | 内训套餐一页纸 |

---

## 6. 商业模式

### 6.1 两层生意

**层 1 — 平台（壁垒）**

- Mission / Path / Checkpoint 引擎  
- Studio 托管与计费（GPU/NPU 时长）  
- Flight Recorder + 可视化  
- Coach（Scoped LLM）  
- Layer Map 框架  

**层 2 — Content Pack（现金流与品牌）**

| 阶段 | Pack | 客群 | 定价直觉 |
|---|---|---|---|
| **现在** | LLM Inference Engineering | Engine 团队、推理开发、昇腾生态 | B2B 内训 ¥2–5万/场；个人 ¥499–1999 |
| **+6–12月** | 系统思维 / 工程诊断（更宽） | 后端、SRE | 订阅 |
| **验证通用性** | 数学（过程可视化） | 竞赛、国际教育 | 与学校/机构合作 |
| **高客单** | 决策与领导力 Mission | 管理层 | 企业定制案例 |

### 6.2 收入结构建议

```text
40%  B2B 内训 / 企业 Pack 授权（含 Studio 时长包）
30%  个人/团队订阅（月费含云 lab 时长）
20%  认证考试 / Capstone 评审（人工+AI）
10%  生态合作（昇腾 / 芯片方培训分包）
```

**不优先**：纯视频售卖、纯文档付费 — 与「过程可见」差异化相悖，且易被 AI 免费内容替代。

### 6.3 竞争定位（一句话）

| 竞品 | 他们卖什么 | 我们卖什么 |
|---|---|---|
| 极客时间 / 慕课 | 讲师 + PPT | **可运行环境 + 过程记录 + 分层对照 + 可验证 Mission** |
| Colab 教程 | 环境 | 环境 + **Pedagogy + Checkpoint** |
| vLLM 官方文档 | 参考 | **Guided Journey + 你的 log 被读懂** |
| 昇腾官方培训 | 工具操作 | **推理白盒 + Case 式归因** |

### 6.4 与 Engine 团队主业的关系

| 关系 | 说明 |
|---|---|
| **不冲突** | 教育是能力外溢；企业内训客户即 Engine 服务对象 |
| **飞轮** | 学员 Mission 产出匿名化 trace → 改进 benchmark / 文档 |
| **边界** | 平台不替代「7×24 生产护航」；高级诊断仍是 Engine SLA |

---

## 7. 演进路线

### Phase 0 — 语言与 schema（1–2 周，当前）

- [x] Pack v1 素材：lab + trace + annotated（本仓库）  
- [ ] 统一命名：Mission / Studio / Flight Recorder / Layer Map / Coach  
- [ ] 定义 Flight Recorder JSON schema v0.1（技术域）  
- [ ] annotated 增加锚点 ID，便于 Coach / UI  

### Phase 1 — 技术 Pack 闭环（8–12 周）

- [ ] 一键 Studio 镜像（Qwen3-8B + 脚本 + trace）  
- [ ] **Trace Timeline MVP**（解析 INFERENCE_TRACE → 甘特图）  
- [ ] **Attention 热力图 MVP**（解析 lab 输出或 hook 导出）  
- [ ] 3 个 Mission + 自动 checkpoint（shape 题、phase 排序题）  
- [ ] Coach v0：固定 prompt + Session log 注入  
- [ ] **付费验证**：10 人早鸟或 1 家企业试点  

### Phase 2 — 可视化与 Coach 加深（+3 个月）

- [ ] Layer Map 双栏 UI（模型 ↔ 框架）  
- [ ] 用户 log vs Expert diff  
- [ ] Pack Graph + prerequisite 推荐  
- [ ] B2B 学习进度看板（经理可见 checkpoint）

### Phase 3 — 第二 Pack 验证通用性（建议数学）

- [ ] 同一 Studio 壳，换 Flight Recorder schema（推导链）  
- [ ] 验证：不换主界面，只换 Mission Pack  

### Phase 4 — CEO / 素质教育（高客单）

- [ ] 决策 Mission + rubric 评分（非唯一标准答案）  
- [ ] 小组沙盘 + Flight Recorder  

---

## 8. 风险与边界

| 风险 | 缓解 |
|---|---|
| 只做文档，不做 UI | Phase 1 强制交付 Timeline MVP |
| Coach 变成 GPT 套壳 | Scoped + 证据锚点 + 默认苏格拉底 |
| NPU 环境成本 | B2B 含时长；Track A 可用 CPU 简化版 |
| 内容太重 | Mission 切片；annotated 不整篇推送 |
| 「通用平台」口号化 | Phase 3 必须换 Pack 验证 schema |
| 与开源 repo 混淆 | 开源教学脚本；商业卖 Studio + Coach + 进度 |

---

## 9. 对当前内容生产的具体指引

### 9.1 还写不写 annotated.md？

**写，但改变用法：**

1. 每个 Section 拆成 **Layer Map 卡片**（< 200 字 + 一图占位）。  
2. 每段加 **锚点 ID** 和 **关联 Mission ID**。  
3. 长延伸学习移到 **Deep Dive**（可选），不进主路径。  
4. 矩阵/数字 → **优先用图**；md 只保留「如何读图」的三句话。

### 9.2 脚本演进

- `run_transformer_lab.py` 增加 `--json-out` 导出 Flight Recorder 友好结构。  
- `INFERENCE_TRACE` 保持 grep 友好，**同时**可被解析器消费。  
- 一个 `mission_manifest.yaml` 描述 Mission 链与 checkpoint 规则。

### 9.3 用户体验金标准

> 学员 **从不** 需要读完 500 行文档才能完成 Mission 1。  
> 文档是 Coach 和 Deep Dive 的燃料，不是主界面。

---

## 10. 附录：从一次 lab 到 Mission 的拆解示例

**Mission A1：Tokenizer 迷雾**

- Brief：给定 prompt「解释一下注意力机制」，预测 `prompt_len`。  
- Studio：改 `PROMPT`，跑 lab，只看 Section 1 输出。  
- Checkpoint：正确说出 12 的构成（7 字 + 5 template token），并指出 `assistant` 后 `\n` 的含义。  
- Recorder 高亮：token 0–11 与 decode 位的关系。  
- Coach 触发问：「若去掉 chat_template，prefill 算力近似降多少？」

**Mission B1：Prefill 矩阵一读**

- Brief：打开 Attention 热力图，只看 Layer 0。  
- Checkpoint：指出 causal 上三角为 0 的一行，并对应到「不能偷看未来」。  
- Layer Map：同一时刻框架层在做什么（尚无 trace 要求）。

**Capstone：一条请求的两层叙事**

- 先跑 `transformer_lab`，再跑 `run_offline_trace.py`。  
- 在 Layer Map 上连线：「`K(1,8,12,128)` 的 seq=12」↔「`phase=kv_alloc` 的 num_new_tokens」。  
- 提交：手绘或工具生成的一张对照图（Flight Recorder 附件）。

---

## 11. 文档索引

| 文档 | 角色 |
|---|---|
| 本文 | 产品 / 商业 / 形态总纲 |
| [`transformer_lab_guide.md`](transformer_lab_guide.md) | Pack v1 模型层导览 |
| [`transformer.lab.annotated.md`](../scripts/inference_trace/transformer.lab.annotated.md) | Expert Reference 样例（将切片入库） |
| [`inference_trace_guide.md`](inference_trace_guide.md) | Pack v1 框架层导览 |
| [`deep_dive_inference_frameworks_mindie_vllm_ascend.md`](deep_dive_inference_frameworks_mindie_vllm_ascend.md) | 专家深潜 / Pack Graph 叶子 |
| [`handbook/01.md`](../handbook/01.md) | B2B 客户痛点与 Engine 定位 |

---

## 12. 待决事项（需要团队对齐）

1. **产品名**：Mission Studio 是否对外、中文品牌名？  
2. **MVP 范围**：Phase 1 是否只做 Timeline，还是热力图同步？  
3. **首个付费客户**：Engine 内训 vs 外部推理团队 vs 昇腾生态？  
4. **开源策略**：脚本开源、平台闭源？还是 Freemium Studio？  
5. **Coach 模型与合规**：私有化部署 vs 公有云 API？  

---

*文档版本：v0.1 · 基于 2026-06 教学实验与产品讨论整理。随 Pack v1 MVP 迭代更新。*
