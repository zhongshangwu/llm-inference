# Ascend vLLM Source Index

> 源码阅读永远围绕机制，不按目录顺序通读。等 `src/ascend-vllm/` 放入后，用 AI 辅助填写具体路径。

---

## 1. 当前源码版本

| 项目 | 值 |
|---|---|
| repo | 待补充 |
| branch | 待补充 |
| commit | 待补充 |
| date | 待补充 |

---

## 2. 重点关注的五条主线

### Request Lifecycle

| 机制 | 待定位文件 |
|---|---|
| add_request | 待定位 |
| LLMEngine | 待定位 |
| AsyncLLMEngine | 待定位 |

### Scheduler

| 机制 | 待定位文件 |
|---|---|
| scheduler | 待定位 |
| schedule() | 待定位 |
| SequenceGroup | 待定位 |
| SchedulerOutputs | 待定位 |

### KV Cache

| 机制 | 待定位文件 |
|---|---|
| block_manager | 待定位 |
| cache_engine | 待定位 |
| block_table | 待定位 |
| slot_mapping | 待定位 |

### Model Runner

| 机制 | 待定位文件 |
|---|---|
| model_runner | 待定位 |
| execute_model() | 待定位 |
| prepare_model_input() | 待定位 |

### Graph

| 机制 | 待定位文件 |
|---|---|
| graph_runner | 待定位 |
| capture() | 待定位 |
| replay() | 待定位 |
| cudagraph batch sizes 配置 | 待定位 |
| eager fallback 分支 | 待定位 |

---

## 3. Case01 优先阅读顺序

配合 Q03（graph batch size）的第一批阅读目标：

```
1. graph_runner → capture / replay / fallback
2. model_runner → execute_model
3. scheduler → schedule() → SchedulerOutputs
4. config → cudagraph batch sizes 定义
```

---

## 4. 使用方式

1. 将 `src/ascend-vllm/` 放入 `src/` 目录
2. 开启 AI 对话，提供本文件 + 具体问题（如 Q03）
3. AI 辅助定位文件路径，回填上表
4. 以问题为导向阅读，不做全量解释
