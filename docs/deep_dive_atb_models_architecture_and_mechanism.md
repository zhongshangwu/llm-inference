# ATB-Models 深度解析：华为 Ascend LLM 推理的算子图引擎

> **副标题**：从模型注册、权重加载、图构建、算子组合到 NPU 执行的全栈剖析，揭示 MindIE 推理性能的底层引擎如何工作。
>
> **定位**：本文是 [`deep_dive_inference_frameworks_mindie_vllm_ascend.md`](deep_dive_inference_frameworks_mindie_vllm_ascend.md) 的姊妹篇。主干文章把 atb-models 作为 MindIE 栈的「模型层 + 加速层」一笔带过，本文则把它**完全展开**，深入到每一层抽象、每一个设计模式、每一条执行路径。
>
> **证据原则**：每个机制性结论均给出**源码证据**（真实文件/类/函数）。凡推断处显式标注「待验证 / 边界」。
>
> **环境锚点**：基于 `src/atb-models/` 与 `src/MindIE-LLM/examples/atb_models/` 当前可见源码。

---

## 如何阅读本文

| Part | 内容 | 对应能力 | 难度 |
|---|---|---|---|
| **I 全景** | ATB 是什么、atb_llm 是什么、与 MindIE 的关系 | 架构认知 | ★★ |
| **II 模型注册与发现** | Router 模式、动态导入、模型类型映射 | 框架机制 | ★★★ |
| **III 推理主循环** | ModelRunner → FlashForCausalLM → forward 全链路 | 执行流程 | ★★★★ |
| **IV 图构建三条路径** | C++ Graph / Python ATB Graph / Python NN Graph (v3) | 核心机制 | ★★★★★ |
| **V 算子组合系统** | CommonOpBuilderManager + 14 种 Builder | 算子理解 | ★★★★ |
| **VI 特征图管理** | ATBGraphManager 的组合式特征图 + 兼容性矩阵 | 高级机制 | ★★★★ |
| **VII 权重管线** | WeightWrapper → 扁平化 → C++ 传递 | 工程细节 | ★★★ |
| **VIII v3 图 DSL** | nn/ 包的惰性图构建 + 算子重载 + 融合 Pass | 前沿设计 | ★★★★★ |
| **IX 与 vLLM-Ascend 对照** | 两条栈的图机制、算子路径、可观测性差异 | 选型决策 | ★★★ |
| **X 性能启示** | 从 atb-models 设计看 MindIE 高利用率的可能来源 | 优化闭环 | ★★★★ |

---

# Part I · 全景：ATB 是什么

## 1. 三层抽象，一个目标

atb-models 的目标很纯粹：**把 HuggingFace 模型定义翻译成能在 Ascend NPU 上高效执行的算子图**。它处于 MindIE 栈的「模型层 + 加速层」：

```text
MindIE 栈（自上而下）
┌─────────────────────────────────────────────────┐
│ 服务层    mindieservice_daemon / HTTP API         │
│ 调度层    C++ Scheduler::Schedule()               │
│ 执行层    Python Generator → PluginManager        │
│─────────────────────────────────────────────────│
│ 模型层  ▶ atb_llm: ModelRunner / FlashForCausalLM │  ← 本文主角
│ 加速层  ▶ ATB: BaseOperation / GraphOperation     │  ← 本文主角
│─────────────────────────────────────────────────│
│ 驱动层    CANN / ACL / GE / Runtime               │
│ 硬件层    Ascend NPU (AI Core: Cube + Vector)     │
└─────────────────────────────────────────────────┘
```

三层抽象各司其职：

| 层 | 组件 | 一句话定位 | 类比（NV 世界） |
|---|---|---|---|
| **ATB** | `_libatb_torch` (C++ 动态库) | 底层算子原语 + 图编译执行 | cuBLAS + FlashAttention + CUDA Graph |
| **atb_llm** | `atb-models/atb_llm/` (Python) | 模型定义 + 权重加载 + 图组合 | TensorRT-LLM 的模型定义层 |
| **atb_speed** | `MindIE-LLM/examples/atb_models/atb_framework/` (C++) | C++ 图实现 + 模型注册工厂 | TensorRT-LLM 的 plugin 层 |

**源码证据**：ATB 库通过 `import _libatb_torch as atb` 加载（`nn/network.py` ~L19），提供 `BaseOperation`（单算子）和 `GraphOperation`（算子图）两个核心原语。

## 2. ATB 的两个核心原语

### 2.1 `atb.BaseOperation`：一个 NPU 算子

`BaseOperation` 封装一个原子 NPU 操作。构造签名：

```python
atb.BaseOperation(
    op_type="Matmul",           # 算子类型名
    op_param=json.dumps({...}), # JSON 参数
    op_name="q_proj"            # 可选的调试名
)
```

常见 `op_type` 包括：`Matmul`、`Elewise`、`RmsNorm`、`PagedAttention`、`Rope`、`Softmax`、`Transpose`、`Cast`、`Slice`、`Repeat`、`AllReduce`、`AllGather` 等。每个 op_type 对应 CANN 栈中的一个或一组 fused kernel。

### 2.2 `atb.GraphOperation`：一张算子图

`GraphOperation` 把多个 `BaseOperation` 组装成一个 DAG，编译后可**一次 replay 在 NPU 上执行**。这正是 MindIE 高利用率的关键——把整个 transformer layer 的几十个算子编译成一张图，减少 host launch 开销。

```python
graph = atb.GraphOperation("model")
graph.add_operation(matmul_op, ["input", "weight"], ["output"])
graph.add_operation(norm_op, ["output"], ["normed"])
graph.add_input_output(input=["input"], output=["normed"])
graph.build()  # 编译图
graph.forward(inputs, outputs, runtime_params)  # 执行
```

**源码证据**：`nn/network.py` ~L175 的 `AtbGraph` 类直接继承 `atb.GraphOperation`，在 `_init_sub_graph` 中通过 `add_operation` 逐个添加算子，最后调用 `build()` 编译。

## 3. atb-models 与 MindIE 的关系

一个关键的心智模型：**atb_llm 提供「是什么」（模型结构、权重、图构建），MindIE-LLM 提供「怎么跑」（服务、调度、批处理、采样）**。

```text
MindIE-LLM                          atb-models
┌──────────────────┐                ┌──────────────────┐
│ text_generator/  │                │ runner/          │
│  Generator       │──forward()──▶ │  ModelRunner     │
│  PluginManager   │                │                  │
│  Scheduler(C++)  │                │ models/          │
│                  │                │  FlashForCausalLM│
│ server/          │                │  ATBGraphManager │
│  HTTP/gRPC API   │                │                  │
│                  │                │ common_op_builders│
│ src/             │                │  14种Builder     │
│  Scheduler       │                │                  │
│  BlockManager    │                │ nn/              │
│  Executor        │                │  Network/Node/   │
└──────────────────┘                │  FusionPass      │
                                    └──────────────────┘
```

集成点（源码证据）：

1. **调用入口**：MindIE 的 `Generator` 调用 `ModelRunner.forward()`（`runner/model_runner.py` ~L1060）。
2. **C++ 模型注册**：`atb_framework/models/` 中的 C++ 模型通过 `REGISTER_MODEL(llama, LlamaDecoderModel)` 宏注册到工厂，Python 侧通过类名 `"llama_LlamaDecoderModel"` 引用（`flash_causal_llama.py` ~L37）。
3. **权重管线**：`WeightWrapper` 把 PyTorch Module 的权重提取成扁平 list，通过 `set_weight()` 传给 C++ 图。
4. **插件系统**：MindIE 的 `PluginManager` 管理投机解码、SplitFuse、prefix cache 等插件，这些插件通过 `InferenceMode` 枚举影响 atb_llm 的图选择。

---

# Part II · 模型注册与发现

## 4. Router 模式：模型的「身份证」

atb_llm 用一套 **Router + 动态导入** 模式实现模型的即插即用。每个模型家族在 `atb_llm/models/<model_type>/` 下有一组标准文件：

```text
atb_llm/models/llama/
├── config_llama.py          # LlamaConfig：模型超参
├── router_llama.py          # LlamaRouter：模型身份证（@dataclass）
├── modeling_llama.py        # FlashLlamaModel：权重加载结构
├── flash_causal_llama.py    # FlashLlamaForCausalLM：推理主类
├── input_builder_llama.py   # InputBuilder：chat template
└── tool_call_process_llama.py  # 工具调用解析（可选）
```

### 4.1 `get_model()`：模型发现的入口

**源码证据**：`atb_llm/models/__init__.py` ~L40

```python
def get_model(model_name_or_path, ...):
    # 1. 读 config.json 获取 model_type
    model_type = config_dict["model_type"]  # 如 "llama", "qwen2"

    # 2. 别名映射（如 deepseek_v3 → deepseekv2）
    model_type = router_model_type(model_type)

    # 3. 动态导入 router 模块
    module = importlib.import_module(f"atb_llm.models.{model_type}.router_{model_type}")

    # 4. 实例化 Router 并返回
    router_class = getattr(module, f"{ModelType}Router")
    return router_class(model_name_or_path, ...)
```

这个设计的精髓是**零硬编码**：新增模型只需在 `models/` 下创建目录和标准文件，`get_model()` 自动发现。

### 4.2 模型类型别名表

**源码证据**：`atb_llm/models/__init__.py` ~L138

```python
model_type_map = {
    "kclgpt": "codeshell",
    "internvl_chat": "internvl",
    "llava_next_video": "llava_next",
    "bunny-qwen2": "bunny",
    "deepseek_v2": "deepseekv2",
    "deepseek_v3": "deepseekv2",    # DeepSeek-V3 复用 V2 的图
    "qwen2_5_vl": "qwen2_vl",
    "ernie4_5_moe": "ernie_moe",
}
```

这意味着 **DeepSeek-V3 和 V2 共享同一套 C++ 图实现**，差异只在 config 和权重。这是 atb-models 高扩展性的体现——同架构模型无需重复开发。

### 4.3 Router：惰性解析的身份证

Router 是一个 `@dataclass`，持有一组惰性属性：

```python
@dataclass
class LlamaRouter(BaseRouter):
    @property
    def config(self): return LlamaConfig.from_pretrained(...)

    @property
    def model_cls(self): return FlashLlamaForCausalLM

    @property
    def input_builder(self): return LlamaInputBuilder(...)
```

**设计意图**：Router 不在 `__init__` 时加载所有资源，而是按需解析。`ModelRunner` 只在真正需要时才访问 `router.config`、`router.model_cls` 等属性。这避免了启动时的不必要 I/O。

### 4.4 当前支持的模型家族（30+）

| 类别 | 模型 |
|---|---|
| **Dense LLM** | LLaMA, Qwen2, Qwen3, ChatGLM, Bloom, Baichuan, InternLM2/3, Mistral, Phi3, MiniCPM, TeleChat, Kimi-K2 |
| **MoE** | Qwen2-MoE, Qwen3-MoE, DeepSeek-V2/V3, Mixtral, GLM-MoE, ERNIE-MoE, Hunyuan |
| **多模态 VLM** | Qwen2-VL, Qwen3-VL, Qwen3-VL-MoE, LLaVA, LLaVA-Next, InternVL, MLlama, GLM4V, GLM41V, VITA, YiVL, Janus |
| **音频** | Qwen2-Audio |
| **Embedding** | Embedding, GTE-Qwen |

---

# Part III · 推理主循环

## 5. ModelRunner：总调度台

**源码证据**：`atb_llm/runner/model_runner.py` ~L145

`ModelRunner` 是 atb-models 的**门面（Facade）**，它把模型发现、权重加载、图初始化、推理执行串成一条线。

### 5.1 初始化流程

```text
ModelRunner.__init__(model_name_or_path, rank, world_size, ...)
  │
  ├─ [1] 初始化分布式环境（HCCL 进程组）
  │
  ├─ [2] get_model(model_name_or_path)  → Router 实例
  │       ├─ 读 config.json → model_type
  │       ├─ 动态导入 router_<model_type>
  │       └─ 返回 Router（惰性）
  │
  ├─ [3] 从 Router 解析 config / tokenizer / model_cls
  │
  ├─ [4] 配置量化类型 / KV cache dtype / LoRA
  │
  └─ [5] 设置 Mapping（TP/EP/PP/DP 进程拓扑）
```

**源码证据**：`ModelRunner.__init__`（~L186）调用 `get_model()`（~L215），然后从 Router 解析 `model_cls`（~L278）。

### 5.2 权重加载

**源码证据**：`ModelRunner.load_weights()`（~L405）

```text
load_weights():
  ├─ GraphType.PYTHON（v3 路径）
  │   └─ SafetensorFileLoader + MindIELLMConfig
  │
  └─ GraphType.CPP（默认 C++ 路径）
      ├─ Weights(model_name_or_path) 创建权重加载器
      ├─ init_model(config, weights) 实例化模型
      │   └─ FlashForCausalLM.__init__()
      │       ├─ 初始化 head 维度、RoPE、attention mask
      │       ├─ 创建 WeightWrapper / AttnWrapper / MlpWrapper
      │       └─ 调用 init_ascend_operations(config)（子类实现）
      │
      └─ 如果 prealloc_weight_mem_on_npu:
          └─ DefaultModelLoader 预分配 NPU 显存
```

### 5.3 forward 执行

**源码证据**：`ModelRunner.forward()`（~L1060）

```python
def forward(self, **kwargs):
    if self.layerwise_disaggregated:
        return self.forward_layerwise_disaggregated(**kwargs)
    return self.model.forward(**kwargs)  # 委托给 FlashForCausalLM
```

`ModelRunner.forward()` 极其简洁——它只是一个分发器，真正的逻辑在 `FlashForCausalLM.forward()` 中。

## 6. FlashForCausalLM：推理的模板方法

**源码证据**：`atb_llm/models/base/flash_causal_lm.py` ~L61

`FlashForCausalLM` 是所有模型推理类的基类，采用**模板方法模式**——定义推理骨架，子类实现具体步骤。

### 6.1 forward 四步曲

**源码证据**：`FlashForCausalLM.forward()`（~L533）

```text
forward(input_ids, position_ids, is_prefill, kv_cache, block_tables, ...):
  │
  ├─ [1] init_ascend_weight()          ← 首次调用时惰性初始化
  │       ├─ WeightWrapper 提取扁平权重列表
  │       ├─ ATBGraphManager.set_param() 设置 C++ 模型类名 + JSON 参数
  │       └─ ATBGraphManager.set_weight() 传递权重给所有图
  │
  ├─ [2] init_kvcache(kv_cache)        ← 设置 KV Cache 指针
  │       └─ graph_manager.set_kv_cache(k_caches, v_caches)
  │
  ├─ [3] prepare_inputs_for_ascend()   ← 打包输入张量
  │       ├─ 计算 cos/sin RoPE embedding
  │       ├─ 构建有序输入张量列表（匹配 C++ 图的 ConstructInTensorMap）
  │       ├─ 应用 Modifier: QLenModifier, LoraModifier, LongSeqModifier
  │       └─ 序列化运行时参数为 JSON（seqLen 等）
  │
  └─ [4] execute_ascend_operator()     ← 执行 ATB 图
          └─ graph_manager.select_and_execute() 选择并执行正确的图变体
              └─ graph.execute(inputs, param) → NPU 执行
```

### 6.2 输入张量的精确对齐

一个关键的工程细节：`prepare_inputs_for_ascend()` 构建的输入张量列表**必须与 C++ 图的 `ConstructInTensorMap()` 严格对齐**。

**源码证据**：`flash_causal_llama.py` ~L325

```python
# self.acl_operation_inputs ordered by void LlamaDecoderModel::ConstructInTensorMap()
# in examples/atb_models/atb_framework/models/llama/model/decoder_model.cpp
acl_operation_inputs = [
    self.placeholder if self.skip_word_embedding else input_ids,  # 0: input_ids
    input_ids if self.skip_word_embedding else self.placeholder,  # 1: input_embedding
    position_ids.to(torch.int32),                                 # 2: positional_ids
    self.cos_embed,                                               # 3: cosine_table
    self.sin_embed,                                               # 4: sine_table
    attention_mask,                                               # 5: attention_mask
    block_tables.to(torch.int32),                                 # 6: block_tables
    slots.to(torch.int32),                                        # 7: slots
    self.placeholder,                                             # 8: kv_cache_idx
    self.placeholder,                                             # 9: token_offset
    self.placeholder,                                             # 10: place_holder
    input_lengths.to(torch.int32),                                # 11: seq_len
    lm_head_indices.to(torch.int64) if is_prefill else ...,       # 12: logits_indices
]
```

这个列表的顺序**对应 C++ 侧 `decoder_model.cpp` 中 `ConstructInTensorMap()` 定义的输入张量顺序**。Python 侧和 C++ 侧通过这个隐式契约耦合——任何一端改动顺序，另一端必须同步。

### 6.3 两个抽象方法

子类必须实现：

| 方法 | 职责 | 调用时机 |
|---|---|---|
| `init_ascend_operations(config)` | 创建图管理器、注册特征图 | `__init__` 时 |
| `init_ascend_weight()` | 提取权重、设置图参数和权重 | 首次 `forward` 时 |

**源码证据**：`flash_causal_lm.py` ~L312/~L317，均为 `@abstractmethod`。

---

# Part IV · 图构建三条路径

这是 atb-models 最核心的设计——**三条独立的图构建路径**，从底层到高层依次是 C++ Graph、Python ATB Graph、Python NN Graph。

## 7. 路径一：C++ Graph（atb_speed）—— 默认路径

这是生产环境的默认路径，性能最高，黑盒度也最高。

### 7.1 C++ 侧的模型定义

**源码位置**：`MindIE-LLM/examples/atb_models/atb_framework/`

```text
atb_framework/
├── core/
│   ├── include/atb_speed/base/model.h    # Model 基类
│   └── model_factory.h                   # REGISTER_MODEL 宏
├── models/
│   ├── llama/
│   │   ├── model/decoder_model.cpp       # LlamaDecoderModel
│   │   └── layer/decoder_layer.cpp       # 每层的 ATB 操作
│   ├── qwen2/
│   ├── deepseekv2/
│   └── ...（每个模型一个目录）
```

**核心数据结构**（`model.h`）：

```cpp
struct Model::Graph {
    std::vector<atb::Tensor> weightTensors;    // 权重张量
    std::vector<atb::Tensor> kCacheTensors;    // K Cache
    std::vector<atb::Tensor> vCacheTensors;    // V Cache
    std::vector<atb::Tensor> inTensors;        // 输入张量
    std::vector<atb::Tensor> outTensors;       // 输出张量
    std::vector<atb::Tensor> internalTensors;  // 中间张量
    std::vector<Node> nodes;                   // 算子节点列表
};

struct Node {
    atb::Operation* operation;      // ATB 算子
    std::vector<atb::Tensor*> inTensors;
    std::vector<atb::Tensor*> outTensors;
    VariantPack variantPack;        // 运行时参数
};
```

### 7.2 模型注册工厂

**源码证据**：`model_factory.h` 中的 `REGISTER_MODEL` 宏

```cpp
REGISTER_MODEL(llama, LlamaDecoderModel)
// 展开后注册到全局工厂，Python 侧通过 "llama_LlamaDecoderModel" 查找
```

Python 侧引用：`flash_causal_llama.py` ~L37

```python
CPP_LLAMA_MODEL_CLASS_NAME = "llama_LlamaDecoderModel"
```

### 7.3 C++ 图的执行流程

```text
Python: graph.execute(inputs, runtime_params)
  │
  ▼
torch.classes.ModelTorch.ModelTorch(model_type)  ← Python-C++ 桥接
  │
  ▼
C++: Model::BuildGraph()           ← 构建节点列表
     Model::ConstructInTensorMap() ← 映射输入张量
     Model::Execute()              ← 逐节点执行
       │
       ▼
     atb::Operation::Execute()     ← 每个节点调用 ATB 算子
       │
       ▼
     CANN kernel → NPU 执行
```

### 7.4 优缺点

| 维度 | 评价 |
|---|---|
| **性能** | 最高——C++ 直接调用 ATB，无 Python 开销 |
| **可控性** | 低——图结构在 C++ 侧定义，Python 只传参 |
| **可观测性** | 低——只能看到 `ModelExecute` 次数，看不到内部节点 |
| **可调试性** | 低——需要 C++ 调试工具 |
| **新模型开发** | 需要同时写 Python 模型定义 + C++ 图实现 |

## 8. 路径二：Python ATB Graph（modeling_atb.py）—— 中间层

这是 C++ Graph 的 Python 镜像，用 `CommonOpBuilderManager` 组合 ATB 算子。

### 8.1 核心类

**源码证据**：`atb_llm/models/base/modeling_atb.py`

| 类 | 职责 |
|---|---|
| `BaseModelATB` | 模型基类，管理 embedding/LM head/layer 的图构建 |
| `BaseAttention` | Attention 层，组合 QKV → RoPE → Attention → Dense |
| `BaseMLP` | MLP 层，组合 GateUp → Activation → Down |
| `BaseRMSNorm` | Norm 层 |
| `AtbGraph` | 继承 `atb.GraphOperation`，图容器 |

### 8.2 图构建示例（Attention）

**源码证据**：`BaseAttention.build_graph()`（~L443）

```text
build_graph(graph, is_prefill):
  ├─ build_qkv_graph(graph)       # QKV 线性投影
  │   └─ CommonOpBuilderManager.get_builder(qkv_linear_param)
  │       .build(graph, tensor_map)
  │
  ├─ build_rope_graph(graph)      # 旋转位置编码
  │   └─ CommonOpBuilderManager.get_builder(rope_param)
  │
  ├─ build_attention_graph(graph, is_prefill)  # 注意力计算
  │   └─ CommonOpBuilderManager.get_builder(attn_param)
  │
  └─ build_dense_graph(graph, is_prefill)      # 输出投影
      └─ CommonOpBuilderManager.get_builder(dense_linear_param)
```

### 8.3 优缺点

| 维度 | 评价 |
|---|---|
| **性能** | 中等——Python 构建图，但执行时仍是 ATB 图 |
| **可控性** | 中等——图结构在 Python 侧定义，可通过 Builder 定制 |
| **可观测性** | 中等——可以看到图节点，但不如 v3 的 FusionPass |
| **新模型开发** | 只需 Python，无需写 C++ |

## 9. 路径三：Python NN Graph（v3）—— 最高层

这是最新的路径，提供一个**计算图 DSL**，用 Python 算子重载惰性构建图。

### 9.1 核心思想：算子重载 = 惰性图构建

**源码证据**：`atb_llm/nn/tensor.py` ~L25

```python
class Tensor:
    def __add__(self, other):
        # 不执行加法，而是往 Network 里推一个 Node
        return Node("Elewise", {"elewiseType": "ELEWISE_ADD"},
                    [self, other], [output_tensor])

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return Node("Elewise", {"elewiseType": "ELEWISE_MULS", "mulsParam": other}, ...)
        return Node("Elewise", {"elewiseType": "ELEWISE_MUL"}, ...)
```

这意味着在 v3 路径中，**写 `y = x + w` 不会执行计算，而是往全局 `Network` 里注册一个 `Elewise ADD` 节点**。整个模型定义过程就是图的构建过程。

### 9.2 Network → Engine 的编译管线

**源码证据**：`nn/network.py` ~L124

```text
Network.build_engine():
  │
  ├─ [1] FusionPassManager.fuse_network(self)
  │       └─ 遍历 15 个 FusionPass，模式匹配并替换节点序列
  │           例如: Add + RmsNorm + Quant → 融合为一个 AddNormQuant 节点
  │
  ├─ [2] _auto_cut()
  │       └─ 每 8 个节点切一刀（cut_point），避免单张图过大
  │
  ├─ [3] Converter.network_to_atbgraph(self)
  │       ├─ 每个 cut_point → 一个 AtbGraph（子图）
  │       └─ 所有子图 → 一个顶层 AtbGraph（最终图）
  │
  └─ [4] 返回 Engine(atb_engine, weights_keys)
```

### 9.3 融合 Pass：编译器级别的优化

**源码证据**：`nn/fusion_pass_register.py` ~L30

已注册的 15 个融合 Pass：

| Pass | 融合内容 | 效果 |
|---|---|---|
| `AddRmsNormPass` | Add + RmsNorm → 单算子 | 减少一次 HBM 读写 |
| `AddNormQuantPerTensorPass` | Add + Norm + Quant → 融合算子 | 减少两次 HBM 读写 |
| `MatmulAllReducePass` | Matmul + AllReduce → 融合 | 计算通信 overlap |
| `SwigluWeightPackPass` | Gate + Up 权重打包 | 减少一次权重读取 |
| `W8A8LinearDequantPerTokenPass` | W8A8 + Dequant → 融合（不可移除） | 量化推理必需 |

**融合 Pass 的匹配机制**（`fusion_pass_base.py` ~L91）：

```text
对目标图中的每个连续子序列:
  if 子序列的 op_type 列表 == pass.nodes_before_fusing 的 op_type 列表:
    if 张量数量和 view 关系也匹配:
      → 替换为 pass.nodes_after_fusing
```

这是**编译器思维**：把图优化看作 pattern-match-then-rewrite，与 LLVM 的 peephole optimization 同构。

### 9.4 三种路径对照

| 维度 | C++ Graph | Python ATB Graph | Python NN Graph (v3) |
|---|---|---|---|
| **构建语言** | C++ | Python | Python（DSL） |
| **图定义方式** | 手动 `add_operation` | Builder 组合 | 算子重载惰性构建 |
| **融合优化** | ATB 内部 | 无 | 15 个 FusionPass |
| **自动切图** | 无 | 无 | 每 8 节点自动切 |
| **支持模型** | 全部 30+ | 部分 | 仅 llama/qwen2/qwen3 |
| **性能** | 最高 | 中等 | 接近 C++（待验证） |
| **开发效率** | 低 | 中 | 最高 |
| **状态** | 生产默认 | 已有模型 | 实验性（deprecated 趋势） |

> **边界说明**：v3 路径目前仅支持 llama/qwen2/qwen3（`flash_causal_lm_atb.py`），且被标注为 deprecated 趋势。生产环境默认使用 C++ Graph 路径。

---

# Part V · 算子组合系统

## 10. CommonOpBuilderManager：算子的「乐高积木」

### 10.1 设计模式：责任链 + 注册表

**源码证据**：`atb_llm/common_op_builders/common_op_builder_manager.py` ~L15

```python
class CommonOpBuilderManager:
    _common_op_builders = []  # 注册表

    @classmethod
    def register(cls, common_op_builder_class):
        cls._common_op_builders.append(common_op_builder_class())

    @classmethod
    def get_builder(cls, param: dict):
        for builder in cls._common_op_builders:
            if builder.is_match(param):
                return builder
        raise RuntimeError(f"No builder found for {param}")
```

这是一个经典的**责任链模式**：每个 Builder 通过 `is_match(param)` 判断自己能否处理给定参数，第一个匹配的 Builder 胜出。

### 10.2 14 种 Builder

| Builder 类型 | 负责的算子组合 | 典型场景 |
|---|---|---|
| `LINEAR` | Matmul + Bias（可选） | QKV/O/MLP 投影 |
| `LINEAR_PARALLEL` | Matmul + AllReduce/AllGather | TP 并行下的线性层 |
| `QKV` | 打包的 QKV Matmul + Split | Packed QKV 投影 |
| `ATTENTION` | PagedAttention / FIA | 注意力计算 |
| `NORM` | RmsNorm / LayerNorm | 层归一化 |
| `ACTIVATION` | SwiGLU / GeLU | MLP 激活函数 |
| `GATE_UP` | 打包的 Gate+Up Matmul | MoE/Dense MLP |
| `ROPE` | Rotary Embedding | 位置编码 |
| `WORD_EMBEDDING` | Embedding lookup | 词嵌入 |
| `POSITIONAL_EMBEDDING` | 位置嵌入 | 非 RoPE 模型 |
| `LM_HEAD` | 最终线性投影 + 采样 | 生成 logits |
| `FUSION_LINEAR` | 融合的线性层 | 量化场景 |
| `INTEGRATED_GMM` | Grouped MatMul | MoE 专家计算 |

### 10.3 Builder 的工作方式

以 `LINEAR` Builder 为例：

```text
Input: param = {
    "op_type": "linear",
    "input_size": 4096,
    "output_size": 4096,
    "has_bias": False,
    "quant_type": "W8A8"
}

Builder.is_match(param):
  → 检查 param["op_type"] == "linear"
  → 检查 quant_type 兼容性
  → return True

Builder.build(graph, tensor_map):
  → 创建 atb.BaseOperation("Matmul", {...})
  → 如果有 bias: 创建 Elewise ADD
  → 如果是量化: 创建 Dequant 算子
  → 把算子添加到 graph
```

---

# Part VI · 特征图管理

## 11. ATBGraphManager：组合式特征图

这是 atb-models 中最精妙的设计之一——用**组合数学**管理 prefill/decode 与各种特征的交叉组合。

### 11.1 问题：特征的组合爆炸

一个模型推理可能同时启用多种特征：

| 特征 | 含义 |
|---|---|
| LoRA | 低秩适配 |
| SplitFuse | 长 prompt 切块 |
| Speculate | 投机解码 |
| FlashComm | 融合通信优化 |

如果每种组合都手动管理，prefill × decode × 2^4 = 32 种图，代码爆炸。

### 11.2 解法：基图 + 特征图 + 自动组合

**源码证据**：`graph_manager.py` ~L21

```text
ATBGraphManager:
  ├─ base_graphs: [PrefillGraphWrapper, DecodeGraphWrapper]
  ├─ registered_graphs: [LoRA, SplitFuse, Speculate, FlashComm, ...]
  ├─ combined_graphs: 自动生成的组合图
  └─ _graph_list: 所有可用图的有序列表
```

**自动组合算法**（`_generate_combinations()` ~L161）：

```text
对每个 base_graph (prefill/decode):
  对 registered_graphs 的每个子集 S:
    if S 中所有图两两兼容（查 COMPATIBLE_MATRIX）:
      创建 CombinedATBGraphWrapper(base + S)
      加入 combined_graphs
```

### 11.3 运行时图选择

**源码证据**：`select_and_execute()`（~L128）

```text
select_and_execute(context, inputs, runtime_param):
  for graph in _graph_list:          # 按优先级遍历
    if graph.activate(context, ...):  # 每个图检查自己是否该激活
      return graph.execute(inputs, runtime_param)  # 第一个激活的图执行
```

`activate()` 的实现示例（`graph_wrapper.py` ~L65）：

```python
class CombinedATBGraphWrapper(ATBGraphWrapper):
    def activate(self, context, runtime_params, **kwargs):
        # 所有子图都激活时，组合图才激活
        for graph in self.atb_graphs:
            if not graph.activate(context, runtime_params, **kwargs):
                return False
        return True
```

### 11.4 兼容性矩阵

**源码证据**：`graph_manager.py` 中的 `COMPATIBLE_MATRIX`

特征图之间并非所有组合都兼容。例如 SplitFuse 和 Speculate 可能冲突（一个切块、一个猜多 token）。`COMPATIBLE_MATRIX` 是一个预定义的兼容性表，`_check_compatibility()` 在生成组合时查表过滤。

### 11.5 具体示例：LLaMA 的图注册

**源码证据**：`flash_causal_llama.py` ~L248

```python
# 注册特征图
if self.adapter_manager is not None:
    self.graph_manager.register_graph(MultiLoraGraphWrapper())
    self.graph_manager.register_graph(SingleLoraGraphWrapper())

if self.prefix_cache_enable:
    self.graph_manager.register_graph(SplitFuseGraphWrapper())

if self.speculate_enable:
    self.graph_manager.register_graph(SpeculateGraphWrapper())

if self.flash_comm_modifier.enable_flash_comm:
    self.graph_manager.register_graph(FlashCommGraphWrapper())

# 设置参数和权重
self.graph_manager.set_param(CPP_LLAMA_MODEL_CLASS_NAME, encoder_param, specified_params)
self.graph_manager.set_weight(self.ascend_weight, specified_weight)
```

最终 `_graph_list` 可能包含：
- `PrefillGraph`（基图）
- `DecodeGraph`（基图）
- `Prefill_SplitFuse`（组合图）
- `Decode_Speculate`（组合图）
- `Decode_Speculate_FlashComm`（三重组合图）
- ...

---

# Part VII · 权重管线

## 12. WeightWrapper：从 Module 到扁平列表

### 12.1 为什么需要扁平化

PyTorch 的 `nn.Module` 用嵌套结构组织权重（`model.layers.0.self_attn.q_proj.weight`），但 C++ ATB 图需要一个**扁平的张量列表**。`WeightWrapper` 负责这个转换。

### 12.2 权重注册流程

**源码证据**：`flash_causal_llama.py` ~L130

```python
def get_weights(self, quantize_type=None):
    attn_wrapper = AttnWrapper(
        norm_name='input_layernorm',
        wrapper_name='self_attn',
        pack_name='query_key_value',
        sep_names=['q_proj', 'k_proj', 'v_proj'],
        o_name='o_proj'
    )
    mlp_wrapper = MlpWrapper(
        norm_name='post_attention_layernorm',
        wrapper_name='mlp',
        pack_name='gate_up_proj',
        sep_names=['gate_proj', 'up_proj'],
        down_name='down_proj'
    )

    weight_wrapper = WeightWrapper(self.soc_info, self.tp_rank, attn_wrapper, mlp_wrapper)
    weight_wrapper.register_embedding(self.model.embed_tokens)

    for i in range(self.num_hidden_layers):
        layer = self.model.layers[i]
        weight_wrapper.register_layer(layer, quantize_type)

    weight_wrapper.register_model_norm(self.model.norm)
    weight_wrapper.register_model_lmhead(self.lm_head)
    return weight_wrapper
```

`WeightWrapper` 按固定顺序注册：**embedding → 每层(attn_norm → QKV → O → mlp_norm → gate_up → down) → final_norm → lm_head**。这个顺序与 C++ 图的 `set_weight()` 期望的列表顺序一致。

### 12.3 量化感知的权重处理

`register_layer()` 内部会根据 `quantize_type` 决定：
- **FLOAT**：直接传递原始权重
- **W8A8**：权重已经是 int8，附带 scale/offset
- **W8A8_PDMIX**：prefill 用 dynamic quant，decode 用 static quant（两套权重）

**源码证据**：`flash_causal_llama.py` ~L162

```python
if self.quantize == QuantType.W8A8_PDMIX:
    weight_wrapper = self.get_weights(quantize_type=QuantType.W8A8_DYNAMIC)  # prefill
    decode_weight_wrapper = self.get_weights(quantize_type=QuantType.W8A8)    # decode
    self.decode_weight = decode_weight_wrapper.weights
```

这就是为什么 `ATBGraphManager` 有 `specified_weights` 参数——不同图变体可能需要不同的权重（如 PDMIX 的 prefill 和 decode 用不同量化精度）。

---

# Part VIII · v3 图 DSL 深入

## 13. nn/ 包：一个计算图 DSL

v3 路径的 `nn/` 包实现了一个**领域特定语言（DSL）**，让模型定义代码看起来像普通 PyTorch，但实际构建的是 ATB 算子图。

### 13.1 Tensor 的算子重载完整列表

**源码证据**：`nn/tensor.py`

| Python 操作 | 映射的 ATB 算子 | 行号 |
|---|---|---|
| `a + b` | `Elewise ADD` | ~L83 |
| `a - b` | `Elewise SUB` | ~L98 |
| `a * b` | `Elewise MUL` / `MULS`（标量） | ~L114 |
| `a / b` | `Elewise REALDIV` / `MULS(1/x)` | ~L143 |
| `a > b` | `Elewise GREATER` | ~L51 |
| `a < b` | `Elewise LESS` | ~L67 |
| `~a` | `Elewise LOGICAL_NOT` | ~L172 |
| `a[i]` | `Slice` | ~L185 |
| `a.to(dtype)` | `Cast` | ~L227 |
| `a.permute(dims)` | `Transpose` | ~L243 |
| `a.reshape(shape)` | 惰性 view tensor | ~L258 |
| `a.repeat(repeats)` | `Repeat` | ~L273 |

### 13.2 nn.Module 的别名系统

**源码证据**：`nn/modules/module.py` ~L16

```python
class Module(nn.Module):
    def add_aliases(self, alias_map):
        # 允许同一参数有多个名字
        # 如 "qkv.weight" 可以同时被 "q_proj.weight" 和 "query.weight" 引用
```

这个设计解决了不同模型对同一层使用不同命名的问题（如 LLaMA 的 `q_proj` vs ChatGLM 的 `query`）。

### 13.3 Parameter 的自动转置

**源码证据**：`nn/parameter.py` ~L56

```python
class Parameter(BaseParameter):
    def __init__(self, prefix, suffix, enable_auto_transpose=False, ...):
        super().__init__()
        self.prefix = prefix
        self.suffix = suffix

    def _check_transpose(self, weight):
        # 根据 SOC 信息和权重形状决定是否需要转置
        # 某些 Ascend 芯片要求权重是 256 对齐的
        if self.soc_info.need_nz and weight.shape[-1] % 256 != 0:
            return TransposeType.NEED_TRANSPOSE
        return TransposeType.NO_TRANSPOSE
```

这是 Ascend 特有的工程细节：不同代芯片对权重布局有不同要求，`Parameter` 自动处理。

### 13.4 分布式通信

**源码证据**：`nn/distributed/distributed.py` ~L190

```python
def all_reduce(send_tensor, process_group, all_reduce_type=AllReduceType.SUM):
    return Node('AllReduce', {
        "rank": process_group.rank,
        "rankSize": process_group.world_size,
        "backend": process_group.backend,
        "reduceType": all_reduce_type.value,
    }, [send_tensor], [output_tensor])
```

在 v3 中，`all_reduce` 不会执行通信，而是往图里推一个 `AllReduce` 节点。这使得通信可以被 `MatmulAllReducePass` 融合——先 Matmul 再 AllReduce 合成一个算子，计算和通信 overlap。

---

# Part IX · 与 vLLM-Ascend 对照

## 14. 两条栈的图机制差异

| 维度 | atb-models (MindIE 栈) | vLLM-Ascend |
|---|---|---|
| **图原语** | `atb.GraphOperation` | `torch.npu.NPUGraph`（ACL Graph） |
| **图构建** | 启动时编译（C++/Python） | 运行时 capture（按 batch 分桶） |
| **图粒度** | 整个 transformer layer 一张图 | 整个 forward 一张图（FULL）或分段（PIECEWISE） |
| **batch 处理** | 图内处理动态 batch | batch 必须 pad 到 capture 桶 |
| **算子选择** | Builder 自动选择 | attention backend 可插拔 |
| **融合优化** | FusionPass（v3）/ ATB 内部 | 依赖 ATB/CANN 算子融合 |
| **可观测性** | 仅 `ModelExecute` 计数 | dispatch 日志 + msprof |

## 15. 算子路径差异

**vLLM-Ascend 的 decode attention**：

```text
FULL_DECODE_ONLY 模式:
  → using_paged_attention() 返回 True
  → 走 _npu_paged_attention（PA 算子）

其他模式:
  → 走 npu_fused_infer_attention_score（FIA 算子）
```

**atb-models 的 decode attention**：

```text
由 C++ 图定义决定（decoder_layer.cpp）:
  → ATB 内部选择 PagedAttention 或 FIA
  → 通过 attnBackend 参数控制（flash_causal_llama.py ~L212）
```

关键差异：vLLM-Ascend 的算子路径是**运行时由 graph mode 决定**的（`FULL_DECODE_ONLY` 开关同时切换 graph 和算子），而 atb-models 的算子路径是**启动时由 C++ 图定义决定**的。

## 16. 可观测性鸿沟

这是选型时的关键考量：

```text
vLLM-Ascend 的 profiling 信息:
  ├─ dispatch 日志: "path=FULL, batch=8, bucket=8"
  ├─ msprof RIExecute: 326 次（graph replay）
  ├─ msprof op summary: 每个 kernel 的 name/duration/wait
  └─ timeline: stream 上每个 task 的精确时间

atb-models / MindIE 的 profiling 信息:
  ├─ xperf: Decode TPS / TPOT / TTFT
  ├─ 内置 benchmark: batch_size / queue_wait_time
  ├─ msprof --sys-devices: 设备级利用率
  └─ ⚠️ 无 kernel name / 无 dispatch 日志 / 无 stream 级 timeline
```

**结论**：atb-models 的图是「黑盒执行」——你知道整个 layer 花了多少时间，但不知道内部哪个算子慢。要深入分析，需要 ATB 内部 profiling 或 MindIE 内部工具（§15 边界）。

---

# Part X · 性能启示

## 17. 从 atb-models 设计看 MindIE 高利用率的来源

回到主干文章 Case01 的核心现象：MindIE 的 AI Core Busy（42–64%）高于 vLLM baseline（23–30%）。从 atb-models 的设计，可以提出以下待验证假设：

### 假设 H1：整层图编译减少 host 开销

atb-models 的 C++ Graph 把整个 transformer layer 编译成一张图（`Model::BuildGraph()`），一次 `execute()` 调用完成整层所有算子。而 vLLM-Ascend 的 PIECEWISE 模式把 forward 切成多个子图，每个子图一次 launch。

**验证方法**：对比 MindIE 的 `ModelExecute` 次数与 vLLM-Ascend 的 `RIExecute` 次数。如果 MindIE 的单次 `ModelExecute` 包含了整层算子，而 vLLM 需要多次 launch，则假设成立。

### 假设 H2：Builder 选择的 kernel 更贴近硬件

`CommonOpBuilderManager` 的 Builder 可以根据 `soc_info`（芯片型号）选择不同的算子实现。例如某些 Builder 在 910B 上用 `MatmulV2`，在 300I 上用 `MatmulV1`。这种**硬件感知的算子选择**可能比 vLLM-Ascend 的通用算子更高效。

**验证方法**：对比两者同一算子（如 QKV Matmul）的 kernel 实现和执行时间。

### 假设 H3：FusionPass 减少 HBM 访问

v3 路径的 15 个 FusionPass 可以把 Add+Norm+Quant 融合成一个算子，减少 HBM 读写。但 v3 目前仅支持 llama/qwen2/qwen3，且状态为 deprecated。C++ 路径的融合依赖 ATB 内部，不可见。

**验证方法**：需要 ATB 内部 profiling 或 MindIE 开发团队的算子融合策略文档。

### 假设 H4：组合图减少了特征切换开销

`ATBGraphManager` 的组合图把多个特征（LoRA/SplitFuse/Speculate）融合到一张图里，避免了特征间的切换开销。而 vLLM-Ascend 的特征切换可能发生在 Python 调度层。

> **严谨表述**：以上四个假设均有设计层面的合理性，但均**未获得运行时证据闭合**。闭合需要 MindIE 的 application-level profiling 或 ATB 内部 profiling，目前受限于 MindIE 的 profiling 边界（主干文章 §15）。

---

## 附录 A · 关键源码索引

| 主题 | 文件 | 关键类/函数 | 行号 |
|---|---|---|---|
| 模型发现 | `atb_llm/models/__init__.py` | `get_model()` | ~L40 |
| 模型路由 | `atb_llm/models/__init__.py` | `model_type_map` | ~L138 |
| 推理入口 | `atb_llm/runner/model_runner.py` | `ModelRunner` | ~L145 |
| 推理基类 | `atb_llm/models/base/flash_causal_lm.py` | `FlashForCausalLM` | ~L61 |
| forward 四步 | `atb_llm/models/base/flash_causal_lm.py` | `forward()` | ~L533 |
| 输入打包 | `atb_llm/models/llama/flash_causal_llama.py` | `prepare_inputs_for_ascend()` | ~L277 |
| 图管理器 | `atb_llm/models/base/graph_manager/graph_manager.py` | `ATBGraphManager` | ~L21 |
| 图选择执行 | `atb_llm/models/base/graph_manager/graph_manager.py` | `select_and_execute()` | ~L128 |
| 图包装器 | `atb_llm/models/base/graph_manager/graph_wrapper.py` | `ATBGraphWrapper` | ~L19 |
| 组合图 | `atb_llm/models/base/graph_manager/graph_wrapper.py` | `CombinedATBGraphWrapper` | ~L52 |
| Python ATB 模型 | `atb_llm/models/base/modeling_atb.py` | `BaseModelATB` | ~L696 |
| Python ATB Attention | `atb_llm/models/base/modeling_atb.py` | `BaseAttention` | ~L193 |
| Builder 管理器 | `atb_llm/common_op_builders/common_op_builder_manager.py` | `CommonOpBuilderManager` | ~L15 |
| v3 Network | `atb_llm/nn/network.py` | `Network` | ~L50 |
| v3 AtbGraph | `atb_llm/nn/network.py` | `AtbGraph` | ~L175 |
| v3 Converter | `atb_llm/nn/network.py` | `Converter` | ~L312 |
| v3 Tensor | `atb_llm/nn/tensor.py` | `Tensor` | ~L25 |
| v3 FusionPass | `atb_llm/nn/fusion_pass_register.py` | 15 个 Pass | ~L30 |
| v3 Parameter | `atb_llm/nn/parameter.py` | `Parameter` | ~L56 |
| C++ 模型基类 | `atb_framework/core/include/atb_speed/base/model.h` | `Model::Graph` | — |
| C++ LLaMA 图 | `atb_framework/models/llama/model/decoder_model.cpp` | `LlamaDecoderModel` | — |

## 附录 B · 设计模式速查

| 模式 | 位置 | 作用 |
|---|---|---|
| **模板方法** | `FlashForCausalLM`（抽象 `init_ascend_operations`/`init_ascend_weight`） | 定义推理骨架，子类填充 |
| **策略 + 注册表** | `get_model()` 动态导入、`CommonOpBuilderManager` | 零硬编码的模型/算子扩展 |
| **单例** | `FusionPassManager.get_instance()`、`get_default_net()` | 全局共享的图构建状态 |
| **装饰器** | `@exception_handler` on `ModelRunner` | OOM 错误处理 |
| **门面** | `ModelRunner` | 统一入口，隐藏内部复杂性 |
| **组合式特征管理** | `ATBGraphManager._generate_combinations()` | 自动处理特征组合爆炸 |
| **惰性图构建** | `Tensor` 算子重载 → `Network` | 写 PyTorch 代码 = 构建 ATB 图 |
| **编译器 Pass** | `FusionPassBase` + 模式匹配 | 图级算子融合优化 |
| **责任链** | `CommonOpBuilderManager.get_builder()` | 算子 Builder 自动选择 |
| **工厂** | `REGISTER_MODEL` + `ModelFactory` | C++ 模型注册与创建 |

## 附录 C · 术语速查

| 术语 | 定义 |
|---|---|
| **ATB** | Ascend Tensor Boost，华为 Ascend NPU 的底层张量计算库 |
| **atb_llm** | ATB 之上的 Python 模型库，提供模型定义、权重加载、图组合 |
| **atb_speed** | MindIE-LLM 中的 C++ 图框架，封装 ATB 为更高层的 Model 抽象 |
| **BaseOperation** | ATB 的单算子原语（如 Matmul、Elewise、RmsNorm） |
| **GraphOperation** | ATB 的算子图原语，多个 BaseOperation 的 DAG |
| **Router** | 模型的「身份证」，惰性解析 config/tokenizer/model_cls |
| **FlashForCausalLM** | 所有推理模型的基类，模板方法模式 |
| **WeightWrapper** | 把 PyTorch Module 权重提取成扁平列表的工具 |
| **CommonOpBuilderManager** | 算子组合的责任链管理器，14 种 Builder |
| **ATBGraphManager** | 特征图的组合式管理器，自动处理 prefill/decode × 特征的交叉 |
| **FusionPass** | v3 路径的图级优化 Pass，模式匹配 + 节点替换 |
| **Network** | v3 路径的图容器，惰性收集 Node |
| **cut_point** | v3 路径的自动切图点，每 8 节点切一刀 |

## 附录 D · 相关文档

| 文档 | 用途 |
|---|---|
| [`deep_dive_inference_frameworks_mindie_vllm_ascend.md`](deep_dive_inference_frameworks_mindie_vllm_ascend.md) | 主干文章：vLLM/vLLM-Ascend/MindIE 三栈全栈深潜 |
| [`deep_dive_mindie_inference_stack_and_profiling.md`](deep_dive_mindie_inference_stack_and_profiling.md) | MindIE 专题：生命周期/scheduler/profiling 边界 |
| [`source_index_for_article.md`](source_index_for_article.md) | 全栈源码索引 |
| [`../05_cases/case01_qwen3_8b_dense/analysis/tech.md`](../05_cases/case01_qwen3_8b_dense/analysis/tech.md) | Case01 profiling 实战 |

---

*文档版本：2026-06-08 · 基于 `src/atb-models/` 与 `src/MindIE-LLM/examples/atb_models/` 当前可见源码 · 凡标「待验证/未闭合」处均需进一步证据。*
