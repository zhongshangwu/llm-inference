# Missing Evidence — Case01

> 指标：[`results/raw_results.md`](../results/raw_results.md)  
> 配置：[`env.md`](../env.md)（四组 test **已确认**）  
> 源码：`src/vllm/`、`src/vllm-ascend/`（v0.18.0 / 0.18.0rc1）  
> 综合分析：[`report.md`](report.md)

---

## P0（阻塞根因结论）

| 证据 | 问题 | 状态 |
|---|---|---|
| 四组 test engine-args | Q03, Q07 | ✅ 已写入 env.md |
| graph 路径统计（FULL vs PIECEWISE） | Q03 | ✅ exp03 §4 |
| msprof API + op busy（C=8，vLLM 三组） | Q03 | ✅ exp03 §5 |
| msprof 总量 + **归一化**（121746 vs 141724） | Q07 C=8 | ✅ exp07 §5.4、report §6.5 |
| **profile 窗口相对 xperf 起止时间** | Q07 H7.3 | ❌ 待记录 |
| **profile 窗口内实际 output token 数** | Q07 per-token 分母 | ❌ 待 xperf individual |
| **141724 vs 121746 dispatch 日志（C=8）** | Q07 H7.4 | ❌ 待补采 |
| msprof Overlap Free 占比（稳态 10s） | Q07 H7.2 | ⚠️ 可 MindStudio 导出 |
| op summary（MindIE vs vLLM） | Q01 | ❌ 未采集 |
| scheduler batch 日志（MindIE） | Q05/Q06 | ✅ API + mstx `batch.csv`（2026-06-07） |
| queue_wait vs TPOT（MindIE） | Q06 | ✅ API + mstx per-rid gap（§4.6.1） |
| mstx prefill 时间轴（MindIE） | H6b | ✅ §4.6.2；`maxQueueDelay` 定量仍缺 |
| NPU util 时序 | Q02 | ⚠️ msprof 估算 busy% 已有 |

## P1（深化）

| 证据 | 状态 |
|---|---|
| MindIE 调度机制（maxBatchSize=4 语义） | ❌ |
| 141724 C=16 msprof（batch=16 步） | ❌ |
| 141724 C=100 CASE01 抽样 log | ❌ |
| MatMul/Attention Input Shapes 对照（两配置） | ❌ |
| ModelExecute 逐次时间戳（replay gap 分布） | ❌ |
| CANN / MindIE 版本号 | ❌ |

## 采集优先级（更新 2026-06-06）

```
已完成
  [x] Q03：log + msprof 113621 vs 121746
  [x] Q07 C≥16：scheduler batch=16
  [x] Q07 C=8：msprof 总量 + per-token/per-replay 归一化

闭合 Q07 C=8 根因（不需重采整段 msprof）
  [ ] P0：msprof 起止时间 vs xperf 压测时间线
  [ ] P0：窗口内精确 output token 数
  [ ] P1：121746 vs 141724 CASE01 dispatch 日志（C=8 同脚本）
  [ ] P1：MindStudio Free 占比截图（稳态 10s）

桌面分析（已完成）
  [x] Q04 四引擎竞争格局 → exp04
  [x] Q05/Q06 MindIE 平台化 xperf 归纳 → exp05

下一采（最高 ROI）
  [ ] MindIE msprof C=1 → Q01 prefill gap（vs 113621 已有）
  [ ] MindIE msprof C=8 → Q02 NPU busy + Q05 平台化是否 NPU 未满

其他
  [ ] 141724 C=16 msprof + C=100 抽样 log
  [x] MindIE batch + queue_wait API → Q05/Q06（exp05 §4）
  [x] MindIE `benchmark.jsonl` forward ms → compute 分量（exp05 §4.5）
  [x] mstx C=8/16/50 → Q05/Q06/H6b（exp05 §4.6；`qwen35-8b-profile/mindie/`）
  [ ] Q07 C=8 根因（搁置）
```

## 读数规范（避免误判）

| 误区 | 正确做法 |
|---|---|
| 「HBM Read 更高所以更快」 | 先看 HBM/replay、HBM/token；总量高可能是结果 |
| 「AI Core Busy 更高所以更优」 | 归一化到 per-token、per-replay |
| 「EventSync 更少所以 TPS 高」 | 141724 per-token sync **更高**；收益来自 replay 更密 |
| 用整段 31s 直接比 | 取中间稳态 10s；排除 warmup/capture |
