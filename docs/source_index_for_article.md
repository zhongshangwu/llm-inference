# Source Index for Inference Framework Article

> 索引范围：`src/MindIE-LLM/`、`05_cases/case01_qwen3_8b_dense/`、MindIE 官方文档（仓库内 `docs/zh/`）  
> 用途：支撑 `docs/deep_dive_mindie_inference_stack_and_profiling.md`

---

## Scheduler

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| 调度主入口 | `src/MindIE-LLM/src/scheduler/scheduler.cpp` | `Scheduler::Schedule` | 决定 prefill/decode 优先级，构造 `SchedulingBudget` |
| decode batch 上限 | `src/MindIE-LLM/src/scheduler/scheduler.cpp` | L297–308 | decode 用 `maxBatchSize`，prefill 用 `maxPrefillBatchSize` |
| queue delay 等待 | `src/MindIE-LLM/src/scheduler/scheduler.cpp` | `Scheduler::WaitingAvoidDummyBatch` | `maxQueueDelayMicroseconds / 1000` ms 循环 sleep |
| 调度日志 | `src/MindIE-LLM/src/scheduler/scheduler.cpp` | L341–347 | `[Scheduler\|Schedule-scheduling]` batch/waiting/running |
| msServiceProfiler 打点 | `src/MindIE-LLM/src/scheduler/scheduler.cpp` | L354–356 | `PROF(L1, Domain("Schedule").Metric("QueueSize", ...))` |
| FCFS policy | `src/MindIE-LLM/src/scheduler/policy/fcfs_policy.cpp` | `FcfsPolicy::Apply` | decode/prefill 候选选择 |
| 动态 batch | `src/MindIE-LLM/src/scheduler/policy/dynamic_batch_size.cpp` | `DynamicBatchSize::ApplyDynamicBatchSize` | PD 混布下动态调整 `maxBatchSize` |
| budget 构造 | `src/MindIE-LLM/src/sequence/scheduling_budget.cpp` | `SchedulingBudget` | `maxNumSeqs_ = maxBatchSize` |
| 默认配置 | `src/MindIE-LLM/src/server/conf/config.json` | `ScheduleConfig` | 默认 `maxBatchSize=200`；Case01 部署为 4 |

---

## Engine / Metrics

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| queue wait 计算 | `src/MindIE-LLM/src/engine/llm_engine.cpp` | `LlmEngine::RecordEngineMetrics` | 上次 response → 本轮调度间隔（μs） |
| batch size 回传 | `src/MindIE-LLM/src/engine/model_exec_output_handler.cpp` | `ModelExecOutputHandler::Entry4Executor` | `response->metrics.batchSize = responsesToCallback.size()` |
| decode 响应日志 | `src/MindIE-LLM/src/engine/model_exec_output_handler.cpp` | L137–140 | `[LlmEngine\|Request-Response] batchsize:` |
| throughput 统计 | `src/MindIE-LLM/src/engine/llm_engine.cpp` | `CalculateThroughput` | prefill/decode tokens/s |

---

## Endpoint / Benchmark API

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| benchmark 开关 | `src/MindIE-LLM/src/server/endpoint/single_req_infer_interface/single_req_vllm_openai_infer_interface.cpp` | L985–1000 | `MINDIE_LLM_BENCHMARK_ENABLE` → API 字段 |
| perf 注入 | `src/MindIE-LLM/src/server/endpoint/single_req_infer_interface/single_req_infer_interface_base.cpp` | `InsertPerfInfoIntoJson` | `batch_size`, `queue_wait_time` |
| perf 类型枚举 | `src/MindIE-LLM/src/server/endpoint/endpoint_def.h` | `PerfInfoType` | `PERF_BATCH_SZIE`, `PERF_QUEUE_WAIT_TIME` |
| metrics JSON | `src/MindIE-LLM/src/server/endpoint/http_wrapper/http_handler.cpp` | `GET /metrics-json` | TTFT/TBT/等待请求数/NPU block |
| msServiceProfiler HTTP | `src/MindIE-LLM/src/server/endpoint/http_wrapper/http_server.cpp` | `server.Request` span | `WITH_PROF` 宏控制 |
| PROF 宏 | `src/MindIE-LLM/src/server/endpoint/endpoint_def.h` | L40–44 | 无 `WITH_PROF` 时 `PROF(...)` 为空 |

---

## Python Generator / ATB Models

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| ATB 模型包装 | `src/MindIE-LLM/mindie_llm/modeling/model_wrapper/atb/atb_model_wrapper.py` | `ATBModelWrapper` | 构造 `atb_llm.runner.ModelRunner` |
| token 生成入口 | `src/MindIE-LLM/mindie_llm/text_generator/generator.py` | `Generator.generate_token` | benchmark 写 `benchmark.jsonl` |
| 插件流水线 | `src/MindIE-LLM/mindie_llm/text_generator/plugins/plugin_manager.py` | `generate_token` | preprocess → forward → sample → postprocess |
| forward 计时 | `src/MindIE-LLM/mindie_llm/text_generator/adapter/generator_torch.py` | `@timer.track_time("forward")` | NPU sync 后计时 |
| benchmark 装饰器 | `src/MindIE-LLM/mindie_llm/utils/decorators/time_decorator.py` | `Timer.track_time` | 写 JSONL |
| 环境变量 | `src/MindIE-LLM/mindie_llm/utils/env.py` | `EnvVar` | `MINDIE_LLM_BENCHMARK_*` |
| Python profiler | `src/MindIE-LLM/mindie_llm/utils/prof/profiler.py` | `span_start/span_end` | `ms_service_profiler` 封装 |
| ATB forward span | `src/MindIE-LLM/examples/atb_models/atb_llm/models/deepseekv2/flash_causal_deepseekv2.py` | `forward` | `prepareInputs` / `operatorExecute` |
| ATB env | `src/MindIE-LLM/examples/atb_models/atb_llm/utils/env.py` | `ATB_PROFILING_ENABLE` | 离线 torch_npu.profiler |
| 离线 profiling | `src/MindIE-LLM/examples/atb_models/examples/run_pa.py` | `profiling` | `torch_npu.profiler.profile` |

---

## Profiling / Environment

| 主题 | 文件 | 类/函数/数据 | 说明 |
|---|---|---|---|
| MIES_PROFILER_MODE | `src/MindIE-LLM/docs/zh/user_guide/user_manual/environment_variable.md` | 表 2 | 服务性能打点开关 |
| MINDIE_LLM_BENCHMARK | 同上 + `src/MindIE-LLM/src/utils/env_util.cpp` | 表 3 | benchmark 文件路径 |
| ATB_PROFILING_ENABLE | 同上 | 表 4 | 离线 ATB profiling |
| WITH_PROF 编译 | `src/MindIE-LLM/src/server/CMakeLists.txt` | L58–61 | 检测 `msServiceProfiler` 头文件 |
| speed_probe 占位 | `src/MindIE-LLM/examples/atb_models/atb_framework/core/utils/speed_probe.cpp` | `SpeedProbe` | 实现在 CANN，仓库内为 stub |

---

## Case01 数据

| 主题 | 文件 | 说明 |
|---|---|---|
| MindIE xperf | `05_cases/case01_qwen3_8b_dense/results/mindie.csv` | test_id `112524`，C=1–100 |
| 部署配置 | `05_cases/case01_qwen3_8b_dense/env.md` | `maxBatchSize=4`，`cacheBlockSize=128` |
| Exp05 现象 | `05_cases/case01_qwen3_8b_dense/experiments/exp05_mindie_platform.md` | Q05/Q06 假设 H5a/H6a |
| vLLM 对比 | `05_cases/case01_qwen3_8b_dense/analysis/tech.md` | msprof / graph 方法论 |

---

## vLLM v1（`src/vllm/`，~0.18，已核验路径）

> 说明：v1 引擎中**没有**旧版 `BlockManager`，KV 生命周期由 `KVCacheManager` + `BlockPool` + `KVCacheCoordinator` 承担；scheduler 不再分 prefill/decode 两个阶段，而是统一 token budget 调度。

### Scheduler

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| 调度主类 | `src/vllm/vllm/v1/core/sched/scheduler.py` | `class Scheduler`（~L68） | v1 调度器，实现 `SchedulerInterface` |
| 调度主循环 | 同上 | `Scheduler.schedule()`（~L339） | 统一 token budget，混合 running/waiting，含 chunked prefill / prefix cache / spec decode |
| 并发上限 | 同上 | `__init__` `max_num_running_reqs`（~L106–111） | `max_num_seqs` → 同时 running 上限；`max_num_batched_tokens` → 每步 token 预算 |
| running cap | 同上 | `schedule()`（~L559） | `len(self.running)==max_num_running_reqs` 时停止接纳新请求 |
| token 预算 / chunked prefill | 同上 | `schedule()`（~L358, 661–671） | `token_budget=max_num_scheduled_tokens` 裁剪 `num_new_tokens` |
| 调度输出 | `src/vllm/vllm/v1/core/sched/output.py` | `class SchedulerOutput`（~L179） | 发给 worker：每请求 token 数、block、spec/encoder 元数据、finished/preempted |
| 异步调度 | `src/vllm/vllm/v1/core/sched/async_scheduler.py` | `class AsyncScheduler`（~L12） | async/spec-decode 调度变体 |
| 配置 | `src/vllm/vllm/config/scheduler.py` | `SchedulerConfig.max_num_seqs`（~L62）/`max_num_batched_tokens`（~L48）/`enable_chunked_prefill`（~L83） | 调度核心旋钮 |

### KV Cache

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| KV 分配器 | `src/vllm/vllm/v1/core/kv_cache_manager.py` | `class KVCacheManager`（~L106），`allocate_slots()`（~L218），`free()`（~L390） | scheduler 侧 KV 分配，封装 block 细节 |
| Block 池 | `src/vllm/vllm/v1/core/block_pool.py` | `class BlockPool`（~L129），`get_new_blocks()`（~L320），`free_blocks()`（~L409） | 持有全部 KV block、free queue、prefix-cache hash |
| Block 元数据 | `src/vllm/vllm/v1/core/kv_cache_utils.py` | `class KVCacheBlock`（~L110） | `block_id` / `ref_cnt` / hash / free-list |
| 多组协调 | `src/vllm/vllm/v1/core/kv_cache_coordinator.py` | `class KVCacheCoordinator`（~L28） | 多 KV group 协调，构造共享 `BlockPool` |
| KV 物理布局 | `src/vllm/vllm/v1/attention/backends/flash_attn.py` | `get_kv_cache_shape()`（~L123） | `(2, num_blocks, block_size, num_kv_heads, head_size)` |

### Engine / 生命周期

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| 同步 API | `src/vllm/vllm/v1/engine/llm_engine.py` | `LLMEngine.add_request()`（~L216），`step()`（~L294） | 输入处理 → core；拉取输出 |
| 异步 API | `src/vllm/vllm/v1/engine/async_llm.py` | `class AsyncLLM`（~L71） | OpenAI server 路径 |
| 引擎核心 | `src/vllm/vllm/v1/engine/core.py` | `EngineCore.step()`（~L378） | **schedule → execute_model → sample_tokens → update_from_output** |
| 执行器 | `src/vllm/vllm/v1/executor/abstract.py` | `Executor.execute_model()`（~L210），`sample_tokens()`（~L230） | RPC 到 worker |

### Model Runner / Graph / Sampling / Attention

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| GPU runner | `src/vllm/vllm/v1/worker/gpu_model_runner.py` | `GPUModelRunner.execute_model()`（~L3555），`_prepare_inputs()`（~L1667），`sample_tokens()`（~L3888） | 持久化 batch、输入准备、前向、采样 |
| cudagraph 模式 | `src/vllm/vllm/config/compilation.py` | `class CUDAGraphMode`（~L51） | `NONE/PIECEWISE/FULL/FULL_DECODE_ONLY/FULL_AND_PIECEWISE`；`FULL_DECODE_ONLY=(FULL,NONE)` |
| capture sizes | 同上 | `CompilationConfig.cudagraph_capture_sizes`（~L566） | 捕获的 batch 桶 |
| 运行时分发 | `src/vllm/vllm/v1/cudagraph_dispatcher.py` | `CudagraphDispatcher.dispatch()`（~L252），`initialize_cudagraph_keys()`（~L163） | 选 FULL/PIECEWISE/NONE + padded batch |
| graph wrapper | `src/vllm/vllm/compilation/cuda_graph.py` | `CUDAGraphWrapper.__call__()`（capture ~L262，replay ~L352） | `torch.cuda.graph()` 捕获 / `replay()` |
| 采样器 | `src/vllm/vllm/v1/sample/sampler.py` | `class Sampler`（~L20），`forward()`（~L67），`sample()`（~L147） | logits 处理 → top-k/top-p → token |
| Attention 抽象 | `src/vllm/vllm/v1/attention/backend.py` | `class AttentionBackend`（~L46），`AttentionMetadataBuilder`（~L469），`AttentionImpl`（~L716） | 后端插件接口 |
| 后端选择 | `src/vllm/vllm/v1/attention/selector.py` | `get_attn_backend()`（~L48） | 平台/配置驱动选择 |

---

## vLLM-Ascend（`src/vllm-ascend/`，~0.18.0rc1，已核验路径）

### Runner / Worker / Platform

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| NPU runner | `src/vllm-ascend/vllm_ascend/worker/model_runner_v1.py` | `NPUModelRunner`（~L222），`execute_model`（~L1138） | 继承 `GPUModelRunner`，NPU buffer/ACL graph/KV |
| 平台插件 | `src/vllm-ascend/setup.py` | `entry_points["vllm.platform_plugins"]`（~L521） | `ascend = vllm_ascend:register` |
| 平台注册 | `src/vllm-ascend/vllm_ascend/__init__.py` | `register()`（~L19） | 返回 `NPUPlatform` |
| 平台主类 | `src/vllm-ascend/vllm_ascend/platform.py` | `NPUPlatform`（~L94），`check_and_update_config`（~L286–399），`get_attn_backend_cls`（~L549） | device=npu，dispatch_key=PrivateUse1，设置 graph mode / attn backend |
| NPU worker | `src/vllm-ascend/vllm_ascend/worker/worker.py` | `NPUWorker`（~L77），`init_device`（~L309），`execute_model`（~L363） | 创建 NPUModelRunner，注册 custom op |

### ACL Graph

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| ACL graph wrapper | `src/vllm-ascend/vllm_ascend/compilation/acl_graph.py` | `ACLGraphWrapper`（~L39），`__call__`（~L106），`ACLGraphEntry`（~L29） | eager/capture(`torch.npu.graph`)/replay(`entry.aclgraph.replay()`) |
| full-graph 参数更新 | 同上 | `set_graph_params`（~L275），`update_full_graph_params`（~L242） | 按 capture size 缓存 attn 参数，replay 前侧流更新 FIA/PA 输入 |
| 是否用 graph | `src/vllm-ascend/vllm_ascend/worker/model_runner_v1.py` | `_use_aclgraph`（~L465） | `cudagraph_mode != NONE` |
| graph 静态 wrapper | `src/vllm-ascend/vllm_ascend/platform.py` | `get_static_graph_wrapper_cls`（~L594） | 返回 `ACLGraphWrapper`（PIECEWISE） |
| 尺寸后处理 | `src/vllm-ascend/vllm_ascend/utils.py` | `update_cudagraph_capture_sizes`（~L424），`update_aclgraph_sizes`（~L456） | SP 过滤后同步 capture sizes |

### Attention / 算子 / KV

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| Ascend attn backend | `src/vllm-ascend/vllm_ascend/attention/attention_v1.py` | `AscendAttentionBackend`（~L65），`AscendAttentionMetadataBuilder`（~L205），`get_kv_cache_shape`（~L92） | GQA paged / FIA |
| FIA 路径 | 同上 | `forward_fused_infer_attention`（~L760） | `torch_npu.npu_fused_infer_attention_score(_v2)` |
| PagedAttention 路径 | 同上 | `forward_paged_attention`（~L841），`forward_impl`（~L911） | `torch_npu._npu_paged_attention`；FULL_DECODE_ONLY decode |
| 路径选择 | `src/vllm-ascend/vllm_ascend/attention/utils.py` | `using_paged_attention`（~L44） | 仅 `FULL_DECODE_ONLY` + `pa_shape_list` 时走 PA |
| MLA / SFA | `src/vllm-ascend/vllm_ascend/attention/mla_v1.py` / `sfa_v1.py` | `AscendMLABackend`（~L67），`AscendSFABackend`（~L68） | DeepSeek MLA / 稀疏注意力 |
| custom op 注册 | `src/vllm-ascend/vllm_ascend/utils.py` | `register_ascend_customop`（~L595） | RMSNorm/MoE/RoPE/linear/MLA 替换 |
| RMSNorm/RoPE | `src/vllm-ascend/vllm_ascend/ops/layernorm.py` / `rotary_embedding.py` | `AscendRMSNorm`（~L28），`AscendRotaryEmbedding` | torch_npu fused |
| C++ kernel 绑定 | `src/vllm-ascend/csrc/torch_binding.cpp` | `TORCH_LIBRARY_EXPAND(_C_ascend, ops)`（~L702） | `torch.ops._C_ascend.*` |
| KV 分配 | `src/vllm-ascend/vllm_ascend/worker/model_runner_v1.py` | `initialize_kv_cache_tensors`（~L2659），`_allocate_kv_cache_tensors`（~L2713），`_align_memory`（~L2653） | int8 buffer，2MiB 对齐（PD 分离） |

### MoE / 通信（扩展研究锚点）

| 主题 | 文件 | 类/函数 | 说明 |
|---|---|---|---|
| Ascend MoE | `src/vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py` | `AscendFusedMoE`（~L287），`AscendSharedFusedMoE`（~L569） | TP/DP/EP/MC2 + EPLB |
| MoE 通信方法 | `src/vllm-ascend/vllm_ascend/ops/fused_moe/moe_comm_method.py` | `setup_moe_comm_method`（~L55），`AlltoAllCommImpl` / `MC2CommImpl` | all-to-all / MC2 dispatch+combine |
| token dispatcher | `src/vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py` | `TokenDispatcherWithAll2AllV` | HCCL all-to-all token 交换 |
| EPLB | `src/vllm-ascend/vllm_ascend/eplb/eplb_updator.py` | `EPLBUpdator` | 专家负载均衡 |
| NPU communicator | `src/vllm-ascend/vllm_ascend/distributed/device_communicators/npu_communicator.py` | `NPUCommunicator`（~L22） | `all_to_all` via torch.distributed |
| PyHCCL | `src/vllm-ascend/vllm_ascend/distributed/device_communicators/pyhccl.py` | `PyHcclCommunicator`（~L37） | `hcclCommInitRank`/`hcclAllReduce` |
| Ascend 并行组 | `src/vllm-ascend/vllm_ascend/distributed/parallel_state.py` | `init_ascend_model_parallel`（~L30），`get_mc2_group`（~L233） | MC2/MLP-TP/EPLB 等进程组 |
| 融合通信 kernel | `src/vllm-ascend/csrc/dispatch_gmm_combine_decode/`、`matmul_allreduce_add_rmsnorm/` | `dispatch_gmm_combine_decode`，`matmul_allreduce_add_rmsnorm` | HCCL 融合 MoE / matmul+allreduce+rmsnorm |
