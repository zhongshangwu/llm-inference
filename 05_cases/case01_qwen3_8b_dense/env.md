# Case01 测试环境

> 硬件：[`../../03_ascend_platform/atlas_800i_a2_910b4.md`](../../03_ascend_platform/atlas_800i_a2_910b4.md)  
> 源码：[`../../src/README.md`](../../src/README.md)

---

## 硬件

| 项目 | 值 |
|---|---|
| 服务器 | Atlas 800I A2（32GB HCCS） |
| NPU | 910B4，HBM 32GB / 卡，800 GB/s |
| Case01 benchmark | **TP=1** |

---

## 软件版本（实测部署）

| 组件 | 版本 | 路径（容器内） |
|---|---|---|
| vllm | **0.18.0+empty** | `/vllm-workspace/vllm` |
| vllm_ascend | **0.18.0rc1** | `/vllm-workspace/vllm-ascend` |
| 本仓库源码 | 与部署同分支 | `src/vllm/`、`src/vllm-ascend/` |

CANN / MindIE / torch-npu 版本待补充。

---

## 模型

| 项目 | MindIE | Ascend vLLM |
|---|---|---|
| 模型 | Qwen3-8B | Qwen3-8B |
| 路径 | `/data/models/qwen3-8b` | `/data/models/qwen3-8b` |
| dtype | ATB（默认） | **float16** |
| max model len | 16384 | 16384 |

---

## xperf 四组测试 ↔ 配置（已确认）

除下表差异外，vLLM 三组共用：`max-model-len=16384`、`dtype=float16`、`gpu-memory-utilization=0.85`、`tensor-parallel-size=1`、`async-scheduling`、tool-call 相关参数。

| test_id | 引擎 | `compilation-config` | `max-num-seqs` |
|---|---|---|---|
| `xperf_qwen3-8b_20260605_112524` | MindIE | —（默认 config.json） | N/A（`maxBatchSize=4`） |
| `xperf_qwen3-8b_20260605_113621` | Ascend vLLM | **无** | **8** |
| `xperf_qwen3-8b_20260605_121746` | Ascend vLLM | **有**（见下） | **8** |
| `xperf_qwen3-8b_20260605_141724` | Ascend vLLM | **有**（同 121746） | **128** |

### 受控 A/B 关系

| 对比 | 唯一变量 | 问题 |
|---|---|---|
| `113621` vs `121746` | 开启 13-bucket cudagraph | **Q03** |
| `121746` vs `141724` | `max-num-seqs` 8→128 | **Q07** |
| `112524` vs `141724` | 引擎 + 全部 vLLM 优化 | **Q04**（综合差距） |

### `compilation-config`（121746 / 141724）

```json
{
  "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 40, 48, 64, 80, 96, 112, 128],
  "cudagraph_mode": "FULL_DECODE_ONLY"
}
```

**注意**：121746 时 `max-num-seqs=8`，实际 decode batch 不会超过 8；bucket 中 `16…128` 仅在 `141724`（max-num-seqs=128）时才有机会被调度命中。

---

## Ascend vLLM 部署（sglang-router，141724 / 当前生产口径）

```bash
sglang-router \
  --model /data/models/qwen3-8b \
  --served-model-name qwen3-8b \
  --port 8080 \
  --replicas 1 \
  --engine vllm \
  --engine-args '
    --max-model-len 16384
    --dtype float16
    --gpu-memory-utilization 0.85
    --tensor-parallel-size 1
    --max-num-seqs 128
    --enable-auto-tool-choice
    --tool-call-parser hermes
    --compilation-config '\''{"cudagraph_capture_sizes":[1,2,4,8,16,32,40,48,64,80,96,112,128],"cudagraph_mode":"FULL_DECODE_ONLY"}'\''
    --async-scheduling
  '
```

---

## MindIE 部署（默认 config.json）

路径：`/usr/local/Ascend/mindie/latest/mindie-service/conf/config.json`

| 配置路径 | 值 | 分析备注 |
|---|---|---|
| `npuDeviceIds` | `[[0]]` | TP=1 |
| `maxSeqLen` | 16384 | |
| `worldSize` | 1 | |
| `backendType` | atb | |
| `cacheBlockSize` | 128 | |
| `maxBatchSize` | **4** | decode batch 上限 |
| `maxPrefillBatchSize` | **4** | |
| `maxQueueDelayMicroseconds` | 5000 | |

---

## 框架配置横向对比

| 配置项 | MindIE | vLLM 113621 | vLLM 121746 | vLLM 141724 |
|---|---|---|---|---|
| decode 并发上限 | maxBatchSize=4 | max-num-seqs=8 | max-num-seqs=8 | max-num-seqs=128 |
| cudagraph | 黑盒 | 无 | 13 buckets | 13 buckets |
| cudagraph_mode | — | — | FULL_DECODE_ONLY | FULL_DECODE_ONLY |

---

## NPU 利用率

| 引擎 / 配置 | NPU 利用率 | 来源 |
|---|---|---|
| MindIE | 42～64% | 手工记录 |
| vLLM 113621 | **~25%** | msprof AI_CORE busy / 31s 窗口 |
| vLLM 121746 | **~31%** | msprof |
| vLLM 141724 | **~50%** | msprof |
| Ascend vLLM 原版 (113621) | 23～30% | 手工记录（与 msprof 一致） |

### msprof 原始数据（C=8，i20-o10）

本地路径：`/Users/zhongshangwu/workspace/megvii/qwen35-8b-profile/{113621,121746,141724}/`  
分析文档：[`analysis/report.md`](analysis/report.md)、[`experiments/exp03_graph_hit_rate.md`](experiments/exp03_graph_hit_rate.md) §5、[`experiments/exp07_max_num_seqs.md`](experiments/exp07_max_num_seqs.md) §5。
