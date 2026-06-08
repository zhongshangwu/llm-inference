# LLM Inference Metrics

> Case01 及后续所有 Case 统一使用的指标口径。

---

## 1. Workload 定义要素

分析任何性能数据前，先确认 workload 一致：

| 参数 | 说明 | Case01 值 |
|---|---|---|
| input length | prompt token 数 | 20 |
| output length | 生成 token 数 | 10 |
| concurrency | 同时活跃请求数 | 1～100 |
| request arrival | 请求到达模式 | 待补充 |
| sampling config | temperature / top_p / top_k | 待补充 |

**不同 workload 的结果不可直接比较。**

---

## 2. Prefill TPS

$$\text{Prefill TPS} = \frac{\text{prefill tokens processed}}{\text{time}}$$

- 衡量 prompt 处理阶段的吞吐
- 受 input length、batch size、attention/GEMM kernel 效率影响
- 高并发时通常更高（batch 更大）

---

## 3. Decode TPS

$$\text{Decode TPS} = \frac{\text{decode tokens generated}}{\text{time}}$$

- 衡量逐 token 生成阶段的吞吐
- 受 batch size、KV cache 访存、graph replay、kernel 效率影响
- **Decode TPS 高 ≠ 单请求延迟低**（可能是大 batch 换吞吐）

---

## 4. TTFT（Time to First Token）

$$\text{TTFT} = t_{\text{first token}} - t_{\text{request sent}}$$

组成：

$$\text{TTFT} = T_{\text{queue}} + T_{\text{schedule}} + T_{\text{prefill}} + T_{\text{sample}}$$

- 用户感知最强的延迟指标
- 高并发时 queue 等待可能主导 TTFT

---

## 5. ITL（Inter-Token Latency）

$$\text{ITL}_i = t_i - t_{i-1}$$

- 衡量每个 token 之间的间隔
- 用于区分「排队慢」vs「decode step 慢」
- **Case01 当前缺失，需补充采集**

---

## 6. E2E（End-to-End Latency）

$$\text{E2E} = t_{\text{finish}} - t_{\text{request sent}}$$

$$\text{E2E} = \text{TTFT} + \sum_{i=1}^{N-1} \text{ITL}_i$$

- 完整请求延迟
- 受 TTFT 和 decode 阶段共同影响

---

## 7. NPU 利用率

- 衡量 NPU 计算资源被有效使用的比例
- 低利用率暗示：host overhead、kernel gap、graph fallback、batch 不足
- Case01：MindIE 42～64%，vLLM 23～30%

---

## 8. 常见误区

| 误区 | 正确理解 |
|---|---|
| Decode TPS 高代表延迟低 | 可能是大 batch 换吞吐，单请求 ITL 可能很高 |
| 只看平均值 | 高并发下应关注 P95/P99，平均值可能掩盖长尾 |
| 不同 input/output length 直接比较 | workload 必须一致 |
| 不同 sampling 策略直接比较 | greedy vs sampling 开销不同 |
| Prefill TPS 和 Decode TPS 可混谈 | 两阶段计算特征完全不同，应分开分析 |
