# Case01 Workload 定义

## 标准 Workload：i20-o10

| 参数 | xperf 配置 | 实测（summary_metrics） |
|---|---|---|
| input length | `--random-input-len 20` | mean ≈ 32 tokens（std ≈ 3） |
| output length | `--random-output-len 10` | mean = 10 tokens |
| 请求数 | `--num-requests 100` | 100 |
| 到达模式 | `--request-rate 100000` | 各并发点均为 `inf`（尽快发送） |
| tokenizer | `--tokenizer gpt2` | — |
| 并发扫描 | 见下表 | 14 个点 |

并发扫描点：`1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 50, 75, 100`

## xperf 命令（实测使用）

```bash
xperf sbench llm \
  --model qwen3-8b \
  --base-url http://10.117.59.87:30004 \
  --dataset-name random \
  --random-input-len 20 \
  --random-output-len 10 \
  --num-requests 100 \
  --request-rate 100000 \
  --max-concurrency 1,2,3,4,6,8,10,12,16,24,32,50,75,100 \
  --tokenizer gpt2 \
  --upload-url http://xperf.brainpp.cn/api/v1/upload \
  --output-dir results/llm_text/qwen3-8b_i20_o10
```

## Sampling（来自 perf_result.json）

| 参数 | 值 |
|---|---|
| temperature | 0.0 |
| top_p | 1.0 |
| max_tokens | 128（引擎配置字段；实际 output len 由 workload 控制为 10） |

## 注意事项

- 不同引擎必须在**相同 xperf 命令**下对比；当前四组测试满足此条件。
- `mean_input_tokens` ≈ 32 而非 20，是 gpt2 tokenizer 与 random length 共同作用的结果；跨测试一致，不影响横向对比。
- 框架部署配置（TP、max_num_seqs、graph bucket 等）**未**写入 xperf `perf_result.json`，见 [`env.md`](env.md)。

## 关联文档

- 原始数据：[`results/raw_results.md`](results/raw_results.md)
- 指标口径：[`../../01_foundation/metrics.md`](../../01_foundation/metrics.md)
