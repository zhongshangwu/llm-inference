# Transformer 推理原理详解

> **基于 Qwen3-8B 真实运行日志**，从零讲清楚一次 LLM 推理的完整过程。
> 目标：工程师能真正理解每一步在做什么，而不只是记住结论。
>
> 正文用 **Transformers 教学脚本**（`run_transformer_lab.py`）讲清数学与 shape；
> **第十三章附录**对照 vLLM 生产推理（Paged KV、`max_num_batched_tokens`、`INFERENCE_TRACE`）。

---

# 第一章：整体流程

先建立一个全局视角，再逐步深入每个环节。

一次完整的 LLM 推理，经历这几个阶段：

```text
用户输入字符串
  ↓
Chat Template 包装
  ↓
Tokenizer 切分成 token id
  ↓
Embedding 把 id 变成向量
  ↓
Prefill：整段 prompt 并行跑过 36 层 Transformer
  ↓
得到 logits，采样出第一个生成 token
  ↓
Decode：每次输入 1 个新 token，循环生成
  ↓
输出文本
```

本文会逐一拆解每一步，重点讲清楚那些"看起来懂了但其实没懂"的地方。

---

# 第二章：Tokenizer 和 Chat Template

## 2.1 用户输入了什么？

本次实验的 prompt：

```text
解释一下注意力机制
```

## 2.2 模型实际看到的是什么？

日志显示：

```text
prompt_len: 12

input_ids:
[151644, 872, 198, 104136, 100158, 108260, 100674, 151645, 198, 151644, 77091, 198]

[0]  151644  '<|im_start|>'
[1]     872  'user'
[2]     198  '\n'
[3]  104136  '解释'
[4]  100158  '一下'
[5]  108260  '注意力'
[6]  100674  '机制'
[7]  151645  '<|im_end|>'
[8]     198  '\n'
[9]  151644  '<|im_start|>'
[10]  77091  'assistant'
[11]    198  '\n'
```

用户只写了一句话，但模型看到的是 12 个 token，而且包含了 `<|im_start|>`、`user`、`assistant` 等内容。

这是怎么来的？

---

## 2.3 Chat Template 是什么？

LLM 在训练时，不是直接喂裸文本，而是按照一种固定的**对话格式**训练的。

Qwen3 的格式大致是：

```text
<|im_start|>system
你是一个助手<|im_end|>
<|im_start|>user
用户说的话<|im_end|>
<|im_start|>assistant
模型回复<|im_end|>
```

这套格式叫 **chat template**，存在模型目录的 `tokenizer_config.json` 里，用 Jinja2 模板语言写的。

当你调用：

```python
tokenizer.apply_chat_template(
    [{"role": "user", "content": "解释一下注意力机制"}],
    add_generation_prompt=True,
    tokenize=True
)
```

它会自动把你的消息包进这套格式，然后 tokenize。

---

## 2.4 为什么要有这套格式？

因为模型是通过**预测下一个 token** 来训练的。

训练时，数据长这样：

```text
<|im_start|>user
解释一下注意力机制<|im_end|>
<|im_start|>assistant
注意力机制是...（模型要学会续写这里）
```

模型学到的是：

> 看到 `<|im_start|>assistant\n` 之后，我应该生成助手的回复。

所以推理时，prompt 末尾必须以 `<|im_start|>assistant\n` 结尾，模型才知道"现在该我说话了"。

如果你不加这个格式，直接把裸文本丢进去，模型可能会输出奇怪的内容，因为它不知道自己处于对话的哪个角色。

---

## 2.5 Tokenizer 是什么？

Tokenizer 做的事情是：

```text
字符串 → token id 列表
```

本模型的词表大小是 `151936`，也就是说模型认识 151936 种 token。

每个 token 对应一个整数 id：

```text
"解释"  → 104136
"一下"  → 100158
"注意力" → 108260
"机制"  → 100674
```

---

## 2.6 为什么不是一个字一个 id？

这是很多人第一次接触 tokenizer 时的疑问。

直觉上，"解释一下注意力机制"有 9 个汉字，为什么只有 4 个 token？

原因是：Qwen3 使用的是 **BPE（Byte Pair Encoding）** 算法。

BPE 的核心思想是：

> 如果某两个字符（或字节）在训练语料里经常紧挨着出现，就把它们合并成一个新 token。

训练过程大致是：

```text
初始：每个字节是一个 token
  ↓
统计所有相邻 token 对的出现频率
  ↓
把最高频的对合并成新 token
  ↓
重复，直到词表达到目标大小
```

所以"注意力"这个词在训练语料里出现频率高，就被合并成了一个 token `108260`。

这样做的好处：

- 常见词用 1 个 token 表示，节省序列长度；
- 生僻词可以拆成多个 token，不会出现 OOV（Out of Vocabulary）问题；
- 英文单词、代码符号都能处理。

---

## 2.7 token 数和字符数的关系

这对理解推理性能很重要：

```text
中文：大约 1~2 个汉字对应 1 个 token
英文：大约 1 个单词对应 1~2 个 token
代码：符号较多，token 数通常比英文多
```

所以：

```text
用户感知的"输入长度" ≠ 模型实际处理的 token 数
```

模型的计算量、KV cache 大小、推理速度，都和 **token 数**相关，而不是字符数。

---

# 第三章：Embedding——为什么是"查表"？

## 3.1 日志

```text
embed_weight: shape=(151936, 4096)
inputs_embeds: shape=(1, 12, 4096)
```

## 3.2 模型为什么不能直接处理 token id？

token id 是整数，比如 `104136`。

整数本身没有任何语义信息。

比如：

```text
104136  →  "解释"
104137  →  可能是某个完全不相关的词
```

id 相差 1，但语义可能天差地别。

如果直接把整数丢进神经网络做矩阵乘法，`104136` 和 `104137` 的计算结果只差一点点，但它们代表的词可能毫无关系。

所以需要把每个 token id 映射到一个**高维向量**，让语义相近的词在向量空间里距离更近。

---

## 3.3 Embedding 矩阵长什么样？

```text
embed_weight: [151936, 4096]
```

这是一个二维矩阵：

```text
行数 = 词表大小 = 151936
列数 = 向量维度 = 4096
```

每一行对应一个 token 的向量表示。

---

## 3.4 为什么叫"查表"？

因为操作非常简单，就是按 id 取出对应那一行：

```python
inputs_embeds = embed_weight[input_ids]
```

比如 `input_ids = [104136, 100158, 108260, 100674]`，就是取出第 104136、100158、108260、100674 行。

这就是"查表"的含义，不涉及任何计算，只是索引操作。

---

## 3.5 这些向量是怎么来的？

这些向量是**训练出来的**，不是手工设计的。

训练开始时，embedding 矩阵是随机初始化的。

训练过程中，模型通过反向传播不断调整这些向量，使得：

- 语义相近的词（比如"高兴"和"开心"）的向量方向接近；
- 语义相反的词（比如"好"和"坏"）的向量方向相差较大；
- 词与词之间的关系可以通过向量运算体现。

---

## 3.6 查完表之后得到什么？

```text
inputs_embeds: [1, 12, 4096]
```

三个维度：

```text
1    = batch size（本次只有 1 条请求）
12   = token 数
4096 = 每个 token 的向量维度
```

可以理解为：

```text
12 个 token，每个 token 用一个 4096 维向量表示。
```

这 12 个向量就是 Transformer 的输入。

---

## 3.7 位置信息在哪里？

注意，embedding 查表只给了每个 token 的**语义向量**，没有位置信息。

也就是说，此时模型还不知道"解释"是第 4 个 token 还是第 1 个 token。

位置信息通过 **RoPE**（旋转位置编码）注入，在 Attention 计算时施加在 Q 和 K 上。

这个后面会详细讲。

---

# 第四章：Transformer 层结构

## 4.1 模型配置

```text
num_hidden_layers: 36
hidden_size: 4096
```

36 层 Transformer，每层的输入和输出都是：

```text
[batch, seq_len, 4096]
```

维度不变，但内容在不断变化——每层都在对这些向量做"加工"。

---

## 4.2 每一层里有什么？

每层大致是：

```text
输入 x: [batch, seq_len, 4096]
  ↓
RMSNorm(x)
  ↓
Self-Attention → 输出 attn_out
  ↓
x = x + attn_out   ← Residual（残差连接）
  ↓
RMSNorm(x)
  ↓
MLP → 输出 mlp_out
  ↓
x = x + mlp_out    ← Residual（残差连接）
  ↓
输出 x: [batch, seq_len, 4096]
```

两个核心组件：

- **Self-Attention**：让 token 之间互相交换信息；
- **MLP**：对每个 token 的向量做非线性变换。

---

## 4.3 Residual（残差连接）是什么？

注意到每个组件后面都有一个 `x = x + output` 的操作。

这叫**残差连接**，意思是：

> 不管这一层学到了什么，都加回原来的输入上，而不是直接替换。

好处是：

- 梯度更容易传播，训练更稳定；
- 即使某一层"什么都没学到"，信息也不会丢失（因为还有原始 x）；
- 允许网络很深（36 层甚至更多）而不退化。

---

## 4.4 MLP 是什么？

MLP（多层感知机）在 Transformer 里的作用常被低估。

它对每个 token 的向量**独立地**做非线性变换：

```text
每个 token 的 4096 维向量
  ↓
线性变换 → 扩展到更高维（Qwen3 约 12288 维）
  ↓
激活函数（SwiGLU）
  ↓
线性变换 → 压缩回 4096 维
```

注意：MLP 是对每个位置**独立**处理的，不同 token 之间没有交互。

token 之间的信息交换只发生在 Attention 里。

MLP 的作用更像是：

> 对已经混合好的信息做进一步的非线性加工，存储和提取知识。

---

# 第五章：Self-Attention 详解

这是 Transformer 最核心的部分，也是最容易一知半解的地方。

## 5.1 Attention 要解决什么问题？

考虑这句话：

```text
解释一下注意力机制
```

当模型处理"机制"这个 token 时，它需要知道这里说的是"注意力"的机制，而不是"发动机"的机制。

也就是说，**每个 token 的含义依赖于它的上下文**。

Attention 的作用就是：

> 让每个 token 在更新自己的表示时，能够"看到"并"参考"其他 token 的信息。

---

## 5.2 Q、K、V 是什么？

每个 token 的 4096 维向量，会通过三个不同的线性变换，分别得到 Q、K、V 三个向量：

```text
hidden state (4096 维)
  ↓ W_Q 矩阵乘法
Q (Query，查询向量)

  ↓ W_K 矩阵乘法
K (Key，键向量)

  ↓ W_V 矩阵乘法
V (Value，值向量)
```

这三个向量的直觉含义：

| 向量 | 含义 |
|---|---|
| **Q** | 这个 token 想要查询什么信息 |
| **K** | 这个 token 能提供什么信息（作为被查询方） |
| **V** | 如果被选中，实际传递的内容是什么 |

---

## 5.3 用一个具体例子理解 Q/K/V

假设序列是：

```text
[0] 注意力
[1] 机制
```

当处理 token `[1] 机制` 时：

- `机制` 的 **Q** 向量表达：「我想知道我是什么类型的机制」；
- `注意力` 的 **K** 向量表达：「我是一种注意力相关的概念」；
- `注意力` 的 **V** 向量表达：「我的具体语义内容是……」

Attention 计算：

```text
Q[机制] · K[注意力] → 分数很高（两者语义相关）
Q[机制] · K[机制]   → 分数也有（自身也有参考价值）
```

然后按分数加权求和 V：

```text
output[机制] = 高权重 × V[注意力] + 低权重 × V[其他token] + ...
```

结果是：`机制` 的向量里融入了 `注意力` 的信息。

---

## 5.4 Attention 的完整计算步骤

**第一步：计算 Q/K/V**

```text
Q = hidden @ W_Q    shape: [batch, seq, 4096] → [batch, seq, 4096]
K = hidden @ W_K    shape: [batch, seq, 4096] → [batch, seq, 4096]
V = hidden @ W_V    shape: [batch, seq, 4096] → [batch, seq, 4096]
```

**第二步：reshape 成多头**

```text
Q: [batch, seq, 4096] → [batch, 32, seq, 128]
K: [batch, seq, 4096] → [batch, 8,  seq, 128]
V: [batch, seq, 4096] → [batch, 8,  seq, 128]
```

（为什么要多头，下一节详细讲）

**第三步：计算 attention scores**

$$
scores = \frac{Q \cdot K^T}{\sqrt{128}}
$$

shape：`[batch, 32, seq, seq]`

**第四步：施加 causal mask**

把上三角（未来位置）设为负无穷，softmax 后变成 0。

**第五步：softmax**

$$
weights = softmax(scores)
$$

每行的权重加起来等于 1。

**第六步：加权求和 V**

$$
output = weights \cdot V
$$

shape：`[batch, 32, seq, 128]`

**第七步：合并多头，投影回 4096 维**

```text
output: [batch, 32, seq, 128] → [batch, seq, 4096]
output = output @ W_O
```

---

## 5.4.1 易混点：scores、softmax 对谁做、乘 V 是什么？

### scores 是什么？

`scores[i, j]` = 位置 **i** 的 Q 与位置 **j** 的 K 有多相关（还没变成概率）。

- **不是**「整条序列共用一个分数」；
- **是** `seq × seq` 的表：每个 token 都要问一遍「我和每个位置有多相关？」（见 5.3 只写了「机制」那一行，完整 prefill 要算 **每一行**）。

`Q · K^T` 是一次性算完所有 `(i, j)` 的矩阵写法，不是算法上多此一举。

### softmax 针对谁？

**针对某一个 query token 的那一行**，在它能看到的所有 key 上做归一化：

```text
           K0    K1    K2   ...  K11
Q0  [  ...  ]  → softmax 这一行 → 权重和 = 1
Q1  [  ...  ]  → softmax 这一行 → 权重和 = 1
...
Q11 [  ...  ]  → softmax 这一行 → 权重和 = 1
```

- Prefill（seq=12）：**12 次**独立的 softmax（12 行）；
- Decode（每步 1 个新 token）：**1 次** softmax（1 行，对全部历史 key）。

### 乘 V 是什么？

```text
output[t] = w[t,0]*V[0] + w[t,1]*V[1] + ...   （每个 w*V 都是 128 维向量）
```

- **K**：用来 **匹配**（像索引）；
- **V**：被匹配上后 **贡献的内容**；
- **weights**：这一行里分给每个位置的比例。

### Prefill vs Decode（Attention 形状）

| | Prefill | Decode（每步） |
|---|---|---|
| Q 的 seq 维 | 12 | 1 |
| scores 最后两维 | `[12, 12]` | `[1, L]`（L 不断增长） |
| softmax 次数 | 12 次（每行一次） | 1 次 |
| 乘 V 得到几个 output | 12 个向量 | 1 个向量 |

---

## 5.5 为什么要除以 $$\sqrt{128}$$？

这是一个数值稳定性问题。

Q 和 K 都是 128 维向量。

两个 128 维向量的点积，数值大小大约是 $$O(\sqrt{128}) \approx 11.3$$。

如果不缩放，点积值会很大，softmax 会变得非常"尖锐"：

```text
未缩放前：scores = [50, 48, 2, 1, ...]
softmax  → [0.88, 0.12, 0.00, 0.00, ...]  ← 几乎只关注一个位置
```

缩放后：

```text
缩放后：scores = [4.4, 4.2, 0.18, 0.09, ...]
softmax  → [0.45, 0.37, 0.10, 0.08, ...]  ← 分布更均匀，梯度更稳定
```

---

## 5.6 Multi-Head：为什么要分成 32 个头？

这是很多人困惑的地方。

### 先理解"一个头"能做什么

一个 Attention head 学到的是一种**特定的关注模式**。

比如某个 head 可能学会：

> 每个动词都去关注它的主语。

另一个 head 可能学会：

> 每个代词都去关注它指代的名词。

### 为什么需要多个头？

因为一个句子里的语义关系是多维的，不同的关系需要同时捕捉。

比如"注意力机制"这个短语：

- 有 head 关注语法结构（"机制"修饰"注意力"）；
- 有 head 关注语义类别（两者都是技术概念）；
- 有 head 关注位置关系（相邻词）；
- 有 head 关注全局上下文（整句话的主题）。

如果只有一个 head，它只能学到一种模式，表达能力有限。

32 个 head 可以同时捕捉 32 种不同的关系。

### 怎么实现多头？

把 4096 维向量拆成 32 份，每份 128 维：

```text
4096 = 32 × 128
```

每个 head 独立地在 128 维子空间里做 Attention：

```text
Head 0: 用 Q[0:128] 和 K[0:128] 计算
Head 1: 用 Q[128:256] 和 K[128:256] 计算
...
Head 31: 用 Q[3968:4096] 和 K[3968:4096] 计算
```

最后把 32 个 head 的输出拼接起来：

```text
32 × 128 = 4096
```

再通过 W_O 投影，得到最终输出。

### 每个 head 学到的东西不同吗？

是的，因为每个 head 有自己独立的 W_Q、W_K、W_V 参数（虽然实现上是一个大矩阵切分），训练时会自动分化出不同的关注模式。

日志里打印的 attention 权重，只是 head-0 的结果，其他 31 个 head 的模式各不相同。

---

## 5.7 Causal Mask：为什么上三角是 0？

日志中 prefill 的 attention 权重：

```text
q[0]: 1.000 0.000 0.000 0.000 ...
q[1]: 0.019 0.981 0.000 0.000 ...
q[2]: 0.002 0.338 0.660 0.000 ...
```

可以看到右上角全是 0，这是 **causal mask** 的效果。

**为什么需要这个？**

Decoder-only 模型是自回归的，生成文本时是从左到右一个 token 一个 token 生成的。

当模型生成位置 t 的 token 时，它不可能知道位置 t+1、t+2 的内容（那些还没生成）。

所以训练时就强制规定：

> 位置 t 的 token 只能看到位置 0 到 t 的内容，不能看到 t+1 及之后的内容。

实现方式是：在 softmax 之前，把 scores 矩阵的上三角设为负无穷：

```text
scores[t, s] = -∞   当 s > t 时
```

softmax 后，$$e^{-\infty} = 0$$，所以这些位置的权重变为 0。

**怎么读 attention 权重矩阵？**

```text
行 = 当前 query 位置（谁在问）
列 = key 位置（在看谁）

q[2]: 0.002 0.338 0.660 0.000 ...
```

这行表示：位置 2 的 token，把 66% 的注意力放在自己（位置 2），33.8% 放在位置 1，0.2% 放在位置 0，位置 3 及之后全是 0（causal mask）。

---

## 5.8 RoPE：位置信息怎么注入？

前面说 embedding 查表不含位置信息。

位置信息通过 **RoPE（Rotary Position Embedding，旋转位置编码）** 注入。

**核心思想**：

在计算 Attention 之前，对 Q 和 K 按照 token 的位置做旋转变换：

```text
Q[t] → rotate(Q[t], position=t)
K[s] → rotate(K[s], position=s)
```

旋转之后，Q[t] 和 K[s] 的点积会自然地包含"相对距离 t-s"的信息。

也就是说：

> 两个 token 之间的距离越远，它们的 Q·K 点积值会受到相应影响。

**为什么只加在 Q 和 K 上，不加在 V 上？**

因为 V 是"被取走的内容"，不需要知道位置；位置信息只影响"谁关注谁"（由 Q·K 决定），不影响"取走什么内容"（由 V 决定）。

---

# 第六章：Prefill——为什么可以并行？

## 6.1 这是很多人困惑的地方

直觉上，语言是序列的，处理"注意力"时应该先处理完"解释一下"。

但 prefill 是**并行**的，12 个 token 同时处理。

这怎么可能？

---

## 6.2 关键：训练和推理的目标不同

**训练时**，模型的目标是：

> 给定前 t 个 token，预测第 t+1 个 token。

对整个序列，这等价于：

```text
给定 [0]，预测 [1]
给定 [0,1]，预测 [2]
给定 [0,1,2]，预测 [3]
...
```

如果串行处理，需要跑 12 次 forward，效率很低。

但注意：这 12 个预测任务是**相互独立**的，可以同时算。

---

## 6.3 Causal Mask 让并行成为可能

通过 causal mask，一次 forward 可以同时完成所有位置的预测：

```text
一次 forward，输入全部 12 个 token
  ↓
Attention 矩阵（12×12），上三角 mask 为 0
  ↓
位置 0 的输出：只看了 token[0]，用于预测 token[1]
位置 1 的输出：只看了 token[0,1]，用于预测 token[2]
位置 2 的输出：只看了 token[0,1,2]，用于预测 token[3]
...
位置 11 的输出：看了全部 12 个 token，用于预测第一个生成 token
```

causal mask 保证了：

> 位置 t 的计算结果，只依赖于位置 0 到 t 的输入，不依赖于 t+1 及之后的输入。

所以虽然是并行计算，但每个位置的结果和串行计算完全一致。

---

## 6.4 用矩阵运算理解并行

整个 prefill 的 Attention，本质上是几个大矩阵乘法：

```text
Q: [1, 32, 12, 128]
K: [1, 32, 12, 128]
V: [1, 32, 12, 128]

scores = Q @ K.T / sqrt(128)   → [1, 32, 12, 12]
scores = mask(scores)          → 上三角设为 -inf
weights = softmax(scores)      → [1, 32, 12, 12]
output = weights @ V           → [1, 32, 12, 128]
```

GPU/NPU 非常擅长并行做矩阵乘法。

12 个 token 的 Q 同时和 12 个 token 的 K 做点积，一次矩阵乘法搞定。

---

## 6.5 Prefill 的输出是什么？

日志：

```text
logits: shape=(1, 12, 151936)
last position argmax: 151667
layer0 K: shape=(1, 8, 12, 128)
past_key_values 层数: 36
```

**logits**：

```text
[1, 12, 151936]
```

每个位置都输出了一个 151936 维的向量，表示"下一个 token 是什么"的概率分布。

推理时只用最后一个位置：

```text
logits[0, -1, :]  →  151936 维向量
  ↓
argmax  →  151667（第一个生成 token）
```

**KV cache**：

prefill 同时为 36 层的每一层，保存了所有 12 个 token 的 K 和 V。

这就是 KV cache，decode 阶段会用到。

---

## 6.6 易混点：prefill 为什么不能只算最后一个 Q？

直觉：「我只要猜下一个 token，用 `logits[0, -1, :]` 不就行了？为什么还要 12 行 attention？」

**对 logits 来说，确实只用最后一个位置。** 但 Attention **不能只算最后一个 Q**，原因有两层：

**原因 A：最后一个 Q 需要「所有人的 K/V」**

```text
Q[11] 匹配 K[0]..K[11]，再混 V[0]..V[11]
```

这些 K/V 必须事先算好并写入 cache；decode 第一步新 token 的 Q 也要对 **全部 12 份历史 K** 打分。

**原因 B：每个位置的 K/V 依赖它自己走完各层**

```text
K[t] = 第 L 层 hidden[t] @ W_K
```

而 `hidden[t]` 来自上一层 attention + MLP。12 个 token 在 36 层里各走各的路径，才能凑齐完整 KV cache。

| 目的 | 需要哪些行 |
|------|------------|
| 生成第一个 token（logits） | 最后一行走完 36 层后的 hidden |
| 建好 KV cache 给 decode | **每一行、每一层** 的 K/V |

中间位置的 logits 推理时可丢弃，但 **算出来的 K/V 不能丢**。

---

# 第七章：KV Cache——为什么需要它？

## 7.1 先理解 decode 的朴素实现

假设 prefill 结束，生成了第一个 token `151667`。

现在要生成第二个 token。

**朴素方法（不用 KV cache）**：

把所有内容拼在一起，重新 forward：

```text
输入：[原始 12 个 token] + [151667]  = 13 个 token
```

再生成第三个 token：

```text
输入：[原始 12 个 token] + [151667] + [198]  = 14 个 token
```

每次都要重新计算所有历史 token 的 Q/K/V，大量重复计算。

---

## 7.2 KV cache 的核心思想

观察 Attention 的计算：

$$
output[t] = \sum_s softmax\left(\frac{Q[t] \cdot K[s]}{\sqrt{d}}\right) \cdot V[s]
$$

当生成新 token 时：

- 历史 token 的 **K 和 V 不会变**（它们的 hidden state 已经固定了）；
- 只有新 token 需要计算新的 Q/K/V；
- 新 token 的 Q 需要和**所有历史 K** 做点积。

所以可以把历史 token 的 K/V 缓存起来，下次直接用，不用重新算。

---

## 7.3 KV cache 存什么？

日志：

```text
layer0 K: shape=(1, 8, 12, 128)
past_key_values 层数: 36
```

存的是**每一层 Attention 里的 K 和 V 投影结果**。

注意：不是 hidden state，不是 token id，而是 K/V 投影。

因为 Attention 计算时直接用的是 K/V，缓存这两个最直接。

---

## 7.4 KV cache 的 shape 解读

```text
layer0 K: (1, 8, 12, 128)
           │  │  │   └── head_dim：每个头的向量维度
           │  │  └────── seq_len：当前已缓存的 token 数
           │  └───────── kv_heads：GQA 只存 8 个头
           └──────────── batch size
```

36 层各有独立的 K 和 V，所以完整 KV cache 是：

```text
36 层 × 2（K 和 V）× [1, 8, seq_len, 128]
```

---

## 7.5 KV cache 显存估算

$$
\text{KV cache 显存} = 2 \times 36 \times batch \times 8 \times seq\_len \times 128 \times 2 \text{ bytes}
$$

其中：
- 第一个 2：K 和 V 各一份；
- 36：层数；
- 8：KV heads（GQA）；
- 128：head_dim；
- 最后 2 bytes：fp16。

代入本实验数值（batch=1，seq_len=12）：

$$
2 \times 36 \times 1 \times 8 \times 12 \times 128 \times 2 = 1,769,472 \text{ bytes} \approx 1.7 \text{ MB}
$$

如果 seq_len 变成 8192：

$$
2 \times 36 \times 1 \times 8 \times 8192 \times 128 \times 2 \approx 1.2 \text{ GB}
$$

**KV cache 和 seq_len 线性相关，长上下文的显存开销主要来自这里。**

---

## 7.6 GQA 如何减少 KV cache？

本模型：

```text
Q heads = 32
KV heads = 8
```

这叫 **GQA（Grouped Query Attention）**。

**普通 MHA（Multi-Head Attention）**：

```text
Q heads = 32
K heads = 32
V heads = 32
```

KV cache 大小正比于 32。

**GQA**：

```text
Q heads = 32
K heads = 8
V heads = 8
```

KV cache 大小正比于 8，是 MHA 的 1/4。

**怎么实现？**

32 个 Q head 分成 8 组，每组 4 个 Q head 共享同一个 K/V head：

```text
Q head 0, 1, 2, 3  →  共享 KV head 0
Q head 4, 5, 6, 7  →  共享 KV head 1
...
Q head 28,29,30,31 →  共享 KV head 7
```

计算时，KV head 0 的 K/V 会被 broadcast（复制）成 4 份，分别和 Q head 0~3 计算。

**为什么 decode 特别受益于 GQA？**

decode 每步都要读全部历史 KV cache。

KV heads 从 32 降到 8，每步读取量减少到 1/4，对 HBM 带宽压力大幅降低。

---

## 7.7 易混点：KV cache 是提前分配，还是运行时增长？

本教学脚本用的是 HuggingFace **`past_key_values`**，和 vLLM 生产环境 **不是同一套内存模型**。别混用结论。

### 教学脚本（Transformers）

```text
prefill:  model(..., use_cache=True)  → 动态分配 [1, 8, 12, 128]
decode:   每步 forward 后 seq_len 维 +1（12 → 13 → 14）
```

- **不会**按 `max_seq_len` 在启动时一次性申请满；
- PyTorch **运行时**扩展 tensor；
- 显存不够时往往在 **运行中 OOM**。

§7.5 的公式描述的是 **当前已缓存多少 token 占多少显存**，不是启动预分配量。

### vLLM 生产（Paged KV Cache）

```text
Engine 启动 → profile 显存 → 一次性分配 block 池
请求运行   → 从池里分配 block id（元数据），写入已有槽位
```

| 维度 | 教学脚本 | vLLM |
|------|----------|------|
| 启动时预分配？ | 否 | **是**（整块 block 池） |
| 运行时还申请显存？ | **是**（tensor 随 seq_len 增长） | 只在池内分配 block，不重复 malloc 大 tensor |
| 不够会怎样？ | 运行中 OOM | 启动失败（max_model_len 放不下）或运行时排队/抢占 |

详见 **第十三章**。

---

# 第八章：Decode 阶段

## 8.1 Decode 的输入

prefill 结束后，第一个生成 token 是 `151667`。

decode step 1 的输入：

```text
input_ids: [151667]  ← 只有 1 个新 token
past_key_values: 36 层 KV cache（seq_len=12）
```

---

## 8.2 Decode 的计算过程

**第一步：Embedding 查表**

```text
[151667] → [1, 1, 4096]
```

只有 1 个 token，所以 seq_len=1。

**第二步：过 36 层 Transformer**

每层 Attention 的计算：

```text
新 token 的 hidden state: [1, 1, 4096]
  ↓
计算新 token 的 Q/K/V
  ↓
新 K/V append 到 cache
  ↓
新 Q 与全部历史 K 做点积（包括 prompt 的 12 个 + 之前生成的 token）
  ↓
加权求和全部历史 V
  ↓
输出新 token 的 hidden state
```

**第三步：lm_head**

```text
[1, 1, 4096] → logits [1, 1, 151936]
```

**第四步：采样**

```text
logits[0, -1, :] → argmax → 下一个 token id
```

---

## 8.2.1 易混点：Q_new、K_new、V_new 怎么算？低效吗？

每层、每步对新 token 的 hidden 做与 prefill **相同**的线性投影 + RoPE：

```text
Q_new = hidden_new @ W_Q   →  [1, 32, 1, 128]
K_new = hidden_new @ W_K   →  [1,  8, 1, 128]
V_new = hidden_new @ W_V   →  [1,  8, 1, 128]
```

然后 `K_new/V_new` append 进 cache；`Q_new` 对 **全部历史 K** 打分 → softmax → 混 **全部历史 V**。

| 操作 | 每步成本 | 是否瓶颈 |
|------|----------|----------|
| 算 1 个 token 的 Q/K/V | 很小，与 L 无关 | 否 |
| 写入 cache | 很小 | 否 |
| **读全部 L 个历史 K/V** | 随 L 线性增长 | **是（带宽密集）** |

§7.1 的「朴素做法」才低效——每步重算所有历史的 Q/K/V。有 cache 后：**历史不重算，只读；新 token 只算一次 Q/K/V**。

三个都要算：Q 用来问历史；K/V 存入 cache，供 **下一步** 别的 token attend 到你。

---

## 8.3 Decode 的 shape 变化

日志：

| Step | Q shape | K 序列长度 |
|---|---|---:|
| prefill | `[1, 32, 12, 128]` | 12 |
| decode 1 | `[1, 32, 1, 128]` | 14 |
| decode 2 | `[1, 32, 1, 128]` | 16 |
| decode 3 | `[1, 32, 1, 128]` | 18 |

**Q 的 seq 维始终是 1**：每次只处理 1 个新 token。

**K 的 seq 维单调增长**：历史越来越长。

---

## 8.4 Decode 的 Attention 权重

日志中 decode step 1 的 head-0 权重：

```text
q[0]: 0.003 0.001 0.000 0.108 0.311 ... 0.466 0.088 ...
```

这只有**一行**，因为只有 1 个新 token 在做 query。

这一行的含义：

> 当前新 token 对所有历史 token（包括 prompt 里的 12 个 token 和之前生成的 token）的注意力分布。

注意：decode 时没有 causal mask 的问题，因为新 token 本来就在序列末尾，它可以看到所有历史。

---

## 8.5 Prefill 和 Decode 的本质区别

| 维度 | Prefill | Decode |
|---|---|---|
| 输入 token 数 | prompt_len（本例 12） | 1 |
| Q 的 seq 维 | 12 | 1 |
| scores shape | `[32, 12, 12]` | `[32, 1, L]` |
| 计算特点 | 大矩阵乘，算力密集 | 小矩阵乘，带宽密集 |
| 性能瓶颈 | 算力（FLOPs） | HBM 读带宽 |
| 用户感知 | 首 token 延迟（TTFT） | 输出速度（TPOT） |

**为什么 decode 是带宽密集的？**

每生成一个 token，只做了很少量的计算（Q 只有 1 个位置），但要读取全部历史 KV cache。

如果上下文有 8K token，每步 decode 都要从显存读：

$$
2 \times 36 \times 8 \times 8192 \times 128 \times 2 \approx 1.2 \text{ GB}
$$

这 1.2 GB 的数据读取，只是为了生成 1 个 token。

所以 decode 的速度主要受 **HBM 带宽**限制，而不是算力。

---

# 第九章：浅层和深层 Attention 的差异

## 9.1 日志对比

Layer 0（浅层）：

```text
q[0]: 1.000 0.000 0.000 ...
q[1]: 0.019 0.981 0.000 ...
q[2]: 0.002 0.338 0.660 ...
```

Layer 35（深层）：

```text
q[1]: 0.913 0.087 0.000 ...
q[7]: 0.927 0.012 0.024 0.003 0.002 0.003 0.005 0.023 ...
```

---

## 9.2 为什么会不同？

**浅层（Layer 0）**：

输入是原始 embedding，每个 token 的向量只包含自身的词义信息，还没有上下文。

浅层 Attention 做的是初步的信息混合：

- 相邻 token 之间的局部关系；
- 基本的语法搭配；
- 格式 token 的识别。

所以 Layer 0 的权重相对"均匀"，关注局部相邻位置。

**深层（Layer 35）**：

经过 35 层的信息混合，每个 token 的向量已经包含了大量上下文信息。

深层 Attention 做的是更高层次的语义整合：

- 全局语义关系；
- 跨句子的指代关系；
- 任务相关的信息汇聚。

所以 Layer 35 的权重更"集中"，常常大量关注序列开头的特殊 token（如 `<|im_start|>`）。

---

## 9.3 不要过度解读单个 head 的权重

需要特别说明：

> attention 权重高 ≠ 那个 token 对结果贡献大。

原因：

1. 有 32 个 head，每个 head 的模式不同，日志只打印了 head-0；
2. MLP 也贡献了大量信息，不在 attention 权重里体现；
3. residual connection 保留了原始信息；
4. 权重高的 V 向量，其内容可能对最终输出影响很小。

attention 权重适合用来**理解模型在做什么**，但不能直接当作因果解释。

---

# 第十章：lm_head 和采样

## 10.1 lm_head 是什么？

经过 36 层 Transformer，最后一个 token 的 hidden state 是：

```text
[1, 1, 4096]
```

lm_head 是一个线性层：

```text
[1, 1, 4096] @ W_lm_head[4096, 151936] → [1, 1, 151936]
```

输出是 151936 维向量，每个维度对应词表里一个 token 的"得分"（logit）。

---

## 10.2 logit 怎么变成概率？

logit 经过 softmax：

$$
P(token_i) = \frac{e^{logit_i}}{\sum_j e^{logit_j}}
$$

得到概率分布。

---

## 10.3 采样策略

**Greedy（贪心）**：

```python
next_token = argmax(logits)
```

直接选概率最高的 token。

本实验用的是 greedy，第一个生成 token 是 `151667`。

**Top-p（nucleus sampling）**：

按概率从高到低排序，累积概率超过 p 时截断，在截断后的候选里随机采样。

**Temperature**：

```python
logits = logits / temperature
```

temperature < 1：分布更尖锐，输出更确定；
temperature > 1：分布更平滑，输出更随机。

---

## 10.4 第一个生成 token 是 151667

日志：

```text
last position argmax: 151667  # Qwen3 thinking 相关特殊 token
```

这是 Qwen3 thinking 模式相关的特殊 token。

Qwen3 有一种"思考模式"，在生成正式回答之前，会先生成一段内部推理过程（thinking），用特殊 token 标记。

所以第一个生成的不是"注意力机制是……"，而是一个进入 thinking 段的控制 token。

---

# 第十一章：完整数据流回顾

```text
用户输入：
"解释一下注意力机制"

  ↓ chat_template 包装

<|im_start|>user
解释一下注意力机制<|im_end|>
<|im_start|>assistant\n

  ↓ tokenizer

input_ids: [151644, 872, 198, 104136, 100158, 108260, 100674, 151645, 198, 151644, 77091, 198]
shape: [1, 12]

  ↓ embedding 查表

inputs_embeds: [1, 12, 4096]
（12 个 token，每个 4096 维向量）

  ↓ 第 0 层 Transformer

  RMSNorm
  Self-Attention:
    Q: [1, 32, 12, 128]
    K: [1,  8, 12, 128]  ← 存入 KV cache
    V: [1,  8, 12, 128]  ← 存入 KV cache
    scores: [1, 32, 12, 12]（causal mask 后上三角为 0）
    output: [1, 32, 12, 128]
  Residual Add
  MLP
  Residual Add

  ↓ 第 1 层 ... 第 35 层（结构相同）

  ↓ 最后一层输出

hidden_states: [1, 12, 4096]

  ↓ lm_head

logits: [1, 12, 151936]

  ↓ 取最后位置

next_token_logits: [151936]

  ↓ argmax

next_token_id = 151667

  ↓ Decode loop

Step 1:
  输入: [151667]
  Q: [1, 32, 1, 128]
  K/V: append 到 cache，cache seq_len: 12 → 13
  attend 全部历史 K（长度 13）
  → next_token = 198（\n）

Step 2:
  输入: [198]
  Q: [1, 32, 1, 128]
  K/V: append，cache seq_len: 13 → 14
  → next_token = 106287（嗯）

Step 3:
  输入: [106287]
  Q: [1, 32, 1, 128]
  K/V: append，cache seq_len: 14 → 15
  → next_token = ...
```

以上数据流对应 **Transformers 教学脚本**（`batch=1`，`past_key_values` 连续增长）。
同一套数学在 vLLM 里如何变成 `schedule` / `kv_alloc` / Paged KV / `max_num_batched_tokens`，见 **第十三章附录**。

---

# 第十二章：关于日志中 cache 每步 +2 的分析

## 12.1 理论上应该是 +1

标准 decode 逻辑：

```text
每步输入 1 个 token
每步 append 1 个 K/V
cache seq_len: 12 → 13 → 14 → 15
```

## 12.2 日志显示 +2

```text
12 → 14 → 16 → 18
```

## 12.3 可能的原因

这需要通过打印实际传入参数来确认，不能直接断言原因。

建议在每个 decode step 前后打印：

```python
print("input_ids:", input_ids)
print("input_ids.shape:", input_ids.shape)
print("position_ids:", position_ids)
print("cache len before:", past_key_values[0][0].shape[-2])

outputs = model(...)

print("cache len after:", outputs.past_key_values[0][0].shape[-2])
```

如果 `input_ids.shape` 显示每步传入了 2 个 token，那就是脚本层的问题。

如果 `input_ids.shape` 显示每步传入了 1 个 token，但 cache 增加了 2，那需要进一步看模型实现。

## 12.4 学习时抓住不变量

无论 +1 还是 +2，核心规律不变：

- Q 的 seq 维恒为 1（每次只处理 1 个新 token）；
- K/V 的 seq 维单调增长；
- position_id 与 token 在序列中的实际位置一致。

---

# 第十三章：附录 — 与 vLLM 生产推理对照

> 基于 `run_offline_trace.py` + `INFERENCE_TRACE=1` 的真实日志（Qwen3-8B on NPU）。
> 正文讲 **数学与 shape**；本章讲 **工程实现** 如何把同一套数学跑在生产环境。

建议阅读顺序：先跑通 `run_transformer_lab.py` → 再跑 `run_offline_trace.py` → grep `INFERENCE_TRACE`。

---

## 13.1 教学脚本 vs vLLM：一张对照表

| 环节 | Transformers 教学脚本 | vLLM trace |
|------|----------------------|------------|
| Tokenize | `tokenizer` / chat template | `phase=tokenize` |
| Embedding | `embed_tokens` | `phase=embed` |
| Prefill forward | `model(input_ids=[1,L])` | `schedule(prefill)` + `forward` |
| KV 存储 | `past_key_values` 连续 tensor | `kv_alloc`（分页 block） |
| Decode forward | `model(input_ids=[1,1], past_kv)` | `schedule(decode)` + `forward` |
| 采样 | `argmax(logits[-1])` | `phase=sample` |
| 出字 | `tokenizer.decode` | `phase=detokenize` |

数学相同；vLLM 额外做 **continuous batching、Paged KV、ACL graph**。

---

## 13.2 Paged KV Cache：block 池怎么工作？

### 核心思想（类比 OS 虚拟内存）

```text
┌─────────────────────────────────────────────────────────┐
│  GPU 一次性分配的大 Tensor（KV 物理池）                   │
│  block 0 │ block 1 │ block 2 │ ... │ block 510 │         │
│ (128tok) │(128tok) │(128tok) │     │ (128tok)  │         │
└─────────────────────────────────────────────────────────┘

每个请求有一张 block_table（逻辑 block → 物理 block_id）
Attention kernel 用 block_table + slot_mapping 读写槽位
```

- **Block**：固定 `block_size`（通常 128）个 token 的 K/V 槽位；
- **block_id**：池内索引（元数据）；`KVCacheBlock` 是管理结构，不是 tensor 本身；
- **启动时**：profile 非 KV 显存 → 剩余显存 ÷ 每 block 字节数 → `num_blocks`。

### 用你的 trace 数字验算

```text
Available KV cache memory: 9.00 GiB
GPU KV cache size: 65,408 tokens
block_size = 128
→ num_blocks = 65408 / 128 = 511
Maximum concurrency for 16,384 tokens per request: 3.99x
→ 511 / ceil(16384/128) = 511/128 ≈ 3.99
```

单 block 每层 K+V（Qwen3-8B）：

```text
page_size = 2 × 128 × 8 × 128 × 2 bytes = 524,288 B/layer
× 36 层 ≈ 18 MiB/block
511 blocks × 18 MiB ≈ 9 GiB
```

### 单 block 字节数公式

```text
page_size_bytes = 2 × block_size × num_kv_heads × head_dim × dtype_bytes
```

### 请求运行时

```text
prompt 4 tokens → ceil(4/128)=1 block → kv_alloc new_block_ids=[1]
decode 每步 +1 token，仍在 block 1 内 → new_block_ids=[]（复用，无新 GPU malloc）
seq 超过 128 → 再拿 block 2、3...
池耗尽 → allocate_slots 返回 None → 排队或抢占（释放低优先级请求的 block）
```

### 启动 vs 运行时

| 时机 | 行为 |
|------|------|
| **启动** | 分配整块池；若连 1 条 `max_model_len` 都放不下 → **启动失败** |
| **运行时** | 只分配 block **元数据**；`new_block_ids=[]` = 复用已有槽位 |

### 常见问题

| 问题 | 机制 |
|------|------|
| 启动失败 max_model_len 太大 | `check_enough_kv_cache_memory`；调 `gpu_memory_utilization` 或降 `max_model_len` |
| 运行时吞吐下降 | block 池满 → 抢占/排队 |
| 显存碎片 | Paged 设计用固定大小 block 复用，避免每请求连续段碎片 |
| 相同 prompt 重复算 | Prefix caching：`block_hash` + `ref_cnt` 共享 block |

---

## 13.3 `max_num_batched_tokens` 与 `max_num_seqs`

vLLM v1 Scheduler **不区分** prefill/decode 阶段，用统一 **token budget**：

```text
token_budget = max_num_batched_tokens   # 你日志里 = 8192
每个请求: num_new = min(剩余未算 tokens, token_budget)
token_budget -= num_new
```

### 两个旋钮的分工

| 旋钮 | 限制对象 | 主要影响 | 谁更敏感 |
|------|----------|----------|----------|
| `max_num_batched_tokens` | 每 engine step 的 **token 总数** | prefill 切块、单步算力、graph 编译上限 | **Prefill** |
| `max_num_seqs` | 同时 **running 的请求数** | decode 并发、KV 占用 | **Decode** |

### 对应 Transformers 教学脚本

**Prefill** — 等价于一次 forward 的「有效 seq_len」：

```text
教学: model(input_ids=[1, prompt_len])     # batch=1
vLLM: 本 step total_tokens = Σ num_scheduled_tokens ≤ max_num_batched_tokens
```

prompt 4 token、上限 8192 → 一步吃完（你 trace：`total_tokens=4`）。
长 prompt + `enable_chunked_prefill` → 多步，每步 ≤ 8192。

**Decode** — 每请求每步通常 1 token：

```text
教学: model(input_ids=[1, 1], past_kv=...)   # 每步 1 token
vLLM: N 个请求拼批 → total_tokens = N × 1
实际 decode batch ≈ min(running 请求数, max_num_seqs, max_num_batched_tokens)
                  ≈ min(running, max_num_seqs)    # 因 N 远小于 8192
```

你 trace：1 请求 decode → `total_tokens=1`。

### ACL graph 预热与参数的关系

```text
Compiling a graph for compile range (1, 8192)
phase=aclgraph num_tokens=8192   ← 按 max_num_batched_tokens 编译最大 prefill shape
phase=aclgraph num_tokens=1      ← decode bucket
```

Worker 缓冲区按 `max_num_batched_tokens` 预分配；实际运行可远小于上限。

---

## 13.4 `INFERENCE_TRACE` 易混点：`step=2` 是什么？

启用：`export VLLM_INFERENCE_TRACE=1`

### `step` / `trace_seq` 不是 engine 步数，也不是 decode 第几步

`step` 是 **每个进程独立** 的全局 trace 事件计数器：

```text
API 主进程:
  phase=tokenize   step=1 trace_role=api
  phase=detokenize step=2 trace_role=api  gen_token_idx=1  ← 第 1 个生成 token「在」

EngineCore 子进程（另一套计数器）:
  phase=schedule   step=425 trace_role=engine
```

**`detokenize step=2` ≠ decode 第 2 步**。它只是 API 进程里第 2 条 trace（第 1 条是 tokenize）。

### 另一类 `step=2`：aclgraph 预热

```text
phase=aclgraph step=2 num_tokens=8192 path=eager
```

Engine 初始化时第 2 层 Transformer 的 graph 编译日志，与业务 decode 无关。

### 应该看哪些字段？

| 字段 | 含义 |
|------|------|
| `trace_seq` / `step` | 本进程内第 N 条 trace 事件 |
| `pid` | 区分 API 进程 vs EngineCore |
| `trace_role=api\|engine` | 哪条进程打的 |
| `gen_token_idx` | detokenize 时第几个 **生成** token |
| `total_tokens` / `num_scheduled_tokens` | 本 engine step 实际算了几个 token |
| `step_kind` | `prefill` / `uniform_decode` / `mixed` |

### kv_alloc 日志怎么读

```text
kv_alloc new_block_ids=[1]     → 从池里新拿 1 个 block（prompt 首次上车）
kv_alloc new_block_ids=[]      → 复用已有 block，无新 GPU malloc
phase=kv_init                  → 启动时 block 池大小（预分配模式）
```

---

## 13.5 建议的下一步实验

```bash
# 1. 教学：看清 Q/K/V shape 与 attention
python scripts/inference_trace/run_transformer_lab.py 2>&1 | tee transformer.lab.log

# 2. 生产 trace：对照本章各 phase
export VLLM_INFERENCE_TRACE=1 VLLM_LOGGING_LEVEL=INFO
python scripts/inference_trace/run_offline_trace.py 2>&1 | tee vllm.trace.log
grep INFERENCE_TRACE vllm.trace.log
```

读 trace 时：**先按 `request_id` 串一条请求，再按 `phase` 看顺序**；不要单独解读某个 `step` 数字。

---

# 第十四章：关键数字速查

| 参数 | 值 | 含义 |
|---|---:|---|
| vocab_size | 151936 | 词表大小 |
| hidden_size | 4096 | 每个 token 的向量维度 |
| num_hidden_layers | 36 | Transformer 层数 |
| num_attention_heads | 32 | Q 的 head 数 |
| num_key_value_heads | 8 | K/V 的 head 数（GQA） |
| head_dim | 128 | 每个 head 的维度（4096/32） |
| prompt_len | 12 | 含 chat template 的 token 数 |
| 用户内容 token | 4 | 解释/一下/注意力/机制 |
| template token | 8 | 特殊 token + role |
| prefill scores shape | `[1,32,12,12]` | 12×12 的注意力矩阵 |
| decode scores shape | `[1,32,1,L]` | 1 个 query 看全部历史 |
| 第一个生成 token | 151667 | Qwen3 thinking token |
| vLLM max_num_batched_tokens | 8192 | 单步 token 预算（trace 实验） |
| vLLM KV 池容量 | 65408 tokens | 511 blocks × 128 |

---

# 第十五章：自测题

## 基础理解

1. 用户输入 9 个汉字，为什么 `prompt_len=12`？多出来的 token 是什么？
2. Tokenizer 为什么不是一个汉字对应一个 token？BPE 的核心思想是什么？
3. Embedding 为什么叫"查表"？查的是什么表？
4. 为什么 embedding 查表之后还需要 RoPE？

## Attention 理解

5. Q、K、V 分别代表什么含义？用自己的话解释。
6. 为什么 Attention scores 要除以 $$\sqrt{128}$$？不除会怎样？
7. 为什么要分成 32 个 head？1 个 head 不够用吗？
8. Causal mask 的作用是什么？如果去掉它会怎样？
9. 为什么 RoPE 只加在 Q 和 K 上，不加在 V 上？

## Prefill 理解

10. Prefill 为什么可以并行处理所有 token？并行和串行的结果一样吗？
11. Prefill 结束后，`logits` 的 shape 是 `[1, 12, 151936]`，为什么有 12 个位置的 logits？推理时用哪个位置？
12. KV cache 里存的是什么？为什么不直接存 hidden state？

## KV Cache 和 Decode 理解

13. 如果不用 KV cache，decode 阶段会有什么问题？
14. `K: [1, 8, 12, 128]` 四个维度分别是什么？
15. 为什么 GQA 能减少 KV cache 的大小？减少了多少？
16. 为什么 decode 阶段是"带宽密集"而不是"算力密集"？
17. Prefill 和 decode 分别对应用户感知的哪个延迟指标？

## 深入思考

18. Layer 0 和 Layer 35 的 attention 权重模式为什么不同？
19. 为什么 attention 权重高不等于那个 token 对输出贡献大？
20. 如果把 seq_len 从 12 增加到 8192，KV cache 显存大约增加多少倍？

## Attention 易混点（第五章附录）

21. `scores[i,j]` 表示什么？softmax 是对一行还是对整表？
22. Prefill 有 12 行 softmax，Decode 每步几次？为什么？
23. `weights · V` 是在算什么？K 和 V 分工有何不同？
24. Prefill 为什么不能只算最后一个位置的 Q？

## vLLM 生产对照（第十三章）

25. 教学脚本的 `past_key_values` 和 vLLM 的 Paged KV 在分配时机上有何不同？
26. vLLM 里 `block` 是什么？`new_block_ids=[]` 和 `new_block_ids=[1]` 各表示什么？
27. `max_num_batched_tokens` 在 prefill 和 decode 分别限制什么？和 `max_num_seqs` 谁更常卡住 decode？
28. `INFERENCE_TRACE` 日志里 `detokenize step=2` 是 decode 第 2 步吗？应该看哪个字段？

---

*本文基于 Qwen3-8B 真实 forward 日志编写。数字会随模型和 prompt 变化，但结构关系不变。*