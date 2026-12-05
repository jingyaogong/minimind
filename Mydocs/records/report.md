# MiniMind 预分配静态 KV Cache 与多轮 Agent Tool-Call 运行时项目报告

日期：2026-11-29  
代码位置：[myfile/infra](../../myfile/infra/README.md)  
原始模型约束：`model/model_minimind.py` 保持 0 改动（`git diff` 为空），通过 `enable_static_kv_cache(model)` 无侵入式挂载。

---

## 1. 问题定义与工程目标

开源 MiniMind 默认在每一轮自回归生成中通过 `torch.cat([past_key_value[0], xk], dim=1)` 动态拼接 KV Cache，且原 `scripts/eval_toolcall.py` 在多轮工具调用时每轮都会重新拼接全量历史对话并重算 Prefill。这在实际 Agent 运行时中带来三个核心问题：

1. **动态显存峰值抖动**：每步 `torch.cat` 必须同时持有旧缓冲区与新分配缓冲区完成拷贝，带来额外的峰值分配增量。
2. **多轮 Agent 重复 Prefill 浪费**：工具返回 Observation 后若重算整段历史，随着上下文变长，重复计算占比急剧膨胀。
3. **畸形输出/工具失败回滚代价高**：当模型输出残缺 JSON 或违反工具 Schema 时，缺少按位置下标实现的 $O(1)$ 状态回滚能力。

本项目完成以下两层耦合改造：
- **底层推理缓存层（`myfile/infra/cache_impl.py`）**：实现单层 `LayerKVCache` 与多层 `StaticKVCache`（固定形状 `[B, capacity, Hkv, D]`），分离 `capacity` 与 `valid_length`，支持原地 `copy_` 写入、`reset()` 复用以及 $O(1)$ `rollback_to(pos)`。修复了带历史上下文的多 token chunk（如 Agent Tool Observation 增量前向）若直接调用 `SDPA(is_causal=True)` 会导致掩码起点错位的问题，强制改用“历史全可见 + 当前块上三角 `-inf`”局部因果掩码。
- **上层 Agent 运行时与护栏层（`myfile/infra/agent_toolcall_harness.py`）**：结合 `trainer/train_agent.py` 的边界标记增量切片技术（`compute_observation_delta_ids`）与 `StaticKVCache`，加入工具 Schema 参数校验、错格式分类 + $O(1)$ KV 回滚重试、滑动窗口死循环检测及 JSONL Trace 持久化。

---

## 2. 架构数据流

```mermaid
flowchart LR
    U["Turn 1: System(Tools) + User Prompt"] --> T1["Prefill 全部 Prompt 写入 StaticKVCache[0:P]"]
    T1 --> G1["逐 Token Decode 生成 &lt;tool_call&gt;"]
    G1 --> V{"Schema &amp; JSON 校验"}
    V -- "畸形 JSON / 缺必填参" --> RB["O(1) rollback_to(P-1) + 重试"]
    RB --> G1
    V -- "重复相同签名" --> DL["滑动窗口死循环熔断"]
    V -- "校验通过" --> EX["执行工具并生成 Observation"]
    EX --> MK["边界标记切片 obs_delta"]
    MK --> INC["增量 Prefill: 仅将 obs_delta 写入 StaticKVCache"]
    INC --> G2["Turn 2+ Decode 最终回答 / 下一次调用"]
    G2 --> TR["持久化 JSONL Trace"]
```

---

## 3. 9 项数值一致性与边界验证（`check_cache.py`）

分别在 **NVIDIA GeForce RTX 4060 (`CUDA float32`, `PyTorch 2.1.0+cu121`)** 与 **CPU (`float32`, `PyTorch 2.14.0+cpu`)** 完成全部 9 项自动化验收（[CUDA 报告](static_cache_verification.json) / [CPU 报告](static_cache_verification_cpu.json)）：

| 用例编号与名称 | 验证内容 | CUDA 最大误差 / 结果 | CPU 最大误差 / 结果 | 状态 |
| --- | --- | --- | --- | --- |
| `case_01_prefill_equivalence` | 整段 prefill 与 `use_cache=False` 对齐 | `0.0` | `0.0` | PASS |
| `case_02_single_token_decode` | 13 步逐 token decode 与完整前向对齐 | `1.07e-6` | `3.58e-7` | PASS |
| `case_03_chunk_with_history` | `[3,2,8]` / `[5,4,4]` 分块增量与未来隔离 | `1.01e-6`（隔离差 `0.0`） | `2.98e-7`（隔离差 `0.0`） | PASS |
| `case_04_batch_isolation` | `batch=2` 篡改样本 1 不影响样本 0 | 样本 0 差 `0.0` | 样本 0 差 `0.0` | PASS |
| `case_05_exact_capacity` | 恰好写满 `capacity=13` 的边界写入读取 | `7.15e-7` | `2.01e-7` | PASS |
| `case_06_overflow_rejection` | `valid=12, cap=13` 时追加 2 token 拒绝且原子回退 | 抛出 `ValueError`，数据无污染 | 抛出 `ValueError`，数据无污染 | PASS |
| `case_07_reset_reuse_isolation` | 写满 13 token 后 `reset()` 再写 7 token 与新缓存比对 | `0.0` | `0.0` | PASS |
| `case_08_gqa_head_mapping` | `Hkv ∈ {1, 2, 4}` 形状、有效字节与 logits 验证 | `<= 1.18e-6` | `<= 4.17e-7` | PASS |
| `case_09_agent_multiturn_prefix_reuse_and_rollback` | Prompt(10)+错生成(6)→回滚→正确(5)+Obs(7)+答(4) | `1.33e-6` | `2.38e-7` | PASS |

---

## 4. 性能基准对照与瓶颈归因（`benchmark_cache.py`）

### 4.1 单轮推理对照：`torch.cat` 动态缓存 vs `StaticKVCache`

模型规格：`L=8, H=768, Hq=8, Hkv=4, head_dim=96`（与 `minimind-3` 同构）。

#### A. NVIDIA GeForce RTX 4060（`float16`，预热 3 次 + 交替测量 7 次中位数）

| 工作负载 | Dyn Prefill (ms) | Static Prefill (ms) | Dyn Decode Mean (ms) | Static Decode Mean (ms) | Dyn Total (ms) | Static Total (ms) | Peak Delta (MB) Dyn → Static |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `p128_n64_b1` | `9.472` | `8.983` | `9.279` | `9.598` | `583.915` | `603.584` (`0.97x`) | `5.036 → 4.586` (**-8.9%**) |
| `p256_n128_b1` | `9.180` | `9.103` | `9.438` | `9.425` | `1197.081` | `1195.699` (`1.00x`) | `10.113 → 9.180` (**-9.2%**) |
| `p512_n128_b1` | `10.221` | `10.756` | `9.825` | `9.881` | `1248.178` | `1255.708` (`0.99x`) | `16.882 → 16.867` (-0.1%) |
| `p128_n64_b4` | `10.234` | `9.271` | `9.701` | `9.923` | `612.480` | `624.898` (`0.98x`) | `21.208 → 18.328` (**-13.6%**) |

#### B. CPU 单机环境（`float32`，预热 1 次 + 交替测量 3 次中位数）

| 工作负载 | Dyn Prefill (ms) | Static Prefill (ms) | Dyn Decode Mean (ms) | Static Decode Mean (ms) | Dyn Total (ms) | Static Total (ms) | 加速比 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `p128_n64_b1` | `57.417` | `58.685` | `9.996` | `9.622` | `675.777` | `651.754` | `1.04x` |
| `p256_n128_b1` | `110.014` | `99.306` | `10.751` | `9.958` | `1465.857` | `1360.225` | `1.08x` |
| `p512_n128_b1` | `204.360` | `198.912` | `11.667` | `10.534` | `1671.480` | `1525.685` | `1.10x` |
| `p128_n64_b4` | `185.918` | `195.989` | `16.107` | `14.955` | `1183.524` | `1125.836` | `1.05x` |

---

### 4.2 多轮 Agent Tool-Call 前缀复用与回滚对照（真实 `minimind-3` 权重）

测试轨迹（含 6 工具 Schema）：Turn 1 Prompt（`771` tokens）→ 畸形生成（`32` tokens）→ 回滚重试正确 Turn 1 调用（`34` tokens）→ Turn 2 Observation（`49` tokens）+ Turn 2 调用（`55` tokens）→ Turn 3 Observation（`51` tokens）+ 最终回答（`28` tokens），最终总序列长度 `988` tokens。

| 维度 | 基线：每轮全量重算 (`full_reprefill`) | 改造：`StaticKVCache` 前缀复用 + $O(1)$ 回滚 | 变化与收益 |
| --- | --- | --- | --- |
| 累计 Prefill 计算 Token 数 | `3,356` tokens | `871` tokens | **节省 74.05% (`2,485` tokens)** |
| CPU (`float32`) 重试恢复阶段耗时 | `756.44 ms` | `370.31 ms` | **2.04x** |
| CPU (`float32`) Turn 2 耗时 | `1064.95 ms` | `660.84 ms` | **1.61x** |
| CPU (`float32`) Turn 3 耗时 | `787.29 ms` | `361.04 ms` | **2.18x** |
| CPU (`float32`) 端到端会话总耗时 | `3334.58 ms` | `2071.59 ms` | **1.61x**（`max_logits_diff = 1.81e-5`） |
| RTX 4060 (`float16`) 端到端会话耗时 | `1439.25 ms` | `1448.55 ms` | `0.99x`（`max_logits_diff = 0.0352`） |

### 4.3 关键反例与深度归因（为什么 GPU 端到端仍为 `0.99x`？）

1. **为什么 CPU 上稳步加速（单轮 `1.10x`、多轮 Agent `1.61x`），而 RTX 4060 上却几乎持平（`0.97x-1.00x`）？**
   - 在 CPU（`float32`）上，内存带宽与矩阵计算是主导瓶颈：消除 `torch.cat` 每步全历史 KV 拷贝（单轮提速 10%）以及省去 74.05% 的 Prefill 计算（多轮提速 1.61x）直接转化为真实端到端加速。
   - 而在 **RTX 4060 + Windows WDDM + Python Eager 模式** 下，`64M` 模型单步前向仅执行极少量 GPU 算力，实测 `post_prefill_forward_mean ≈ 9.3–9.9 ms/step`，甚至一次 `771`-token prefill 也仅耗时 `~9–11 ms`。结合本仓库前期 [Nsight Systems 时间线实测](Lab04_profile_2026-11-02.md)，这一 `~9.5 ms` 下限主要由 **Python 调度与 Windows WDDM CUDA kernel 启动开销** 主导。在 3 轮会话中，149 个逐 token decode 步骤耗时约 `1,415 ms`，占总耗时的 **98%**，从而完全掩盖了 74.05% prefill token 的算力节省。
2. **预分配静态 KV Cache 在 GPU 上的真实价值**：
   - **峰值显存分配收敛**：消除 `torch.cat` 双倍临时张量峰值，在 `p128_n64_b4` 上显存分配增量峰值从 `21.21 MB` 降至 `18.33 MB`（**-13.6%**）。
   - **解锁后续图优化的前提**：`CUDA Graphs` / `torch.compile(mode="reduce-overhead")` 要求张量内存地址与形状固定不变；若继续使用每步动态变长的 `torch.cat` 则无法捕获 CUDA Graph，因此 `StaticKVCache` 是后续消除 `9.5 ms/step` 主机启动开销、对接 `nano-vllm` PagedAttention 的前置基础设施。

---

## 5. 多轮 Agent Tool-Call 运行时与护栏评测（`agent_toolcall_harness.py`）

在 RTX 4060 上使用真实 `minimind-3` 权重跑通 6 组自动化评测与故障注入用例（原始轨迹见 [agent_harness_traces.jsonl](agent_harness_traces.jsonl)）：

| 用例 ID | 场景类型 | 实际 / 朴素 Prefill Tokens | Prefill 节省率 | 回滚次数 | 最终状态与观测结果 |
| --- | --- | --- | --- | --- | --- |
| `case_1_math` | 数学计算（`256 * 37`） | `402 / 806` | `50.12%` | `0` | `COMPLETED` → 准确返回 `9472` |
| `case_2_unit_convert` | 单位换算（100 km→miles） | `453 / 903` | `49.83%` | `0` | `COMPLETED` → 准确返回约 `62.14` 英里 |
| `case_3_weather` | 天气查询（北京） | `402 / 777` | `48.26%` | `0` | `COMPLETED`（**捕获真实幻觉 Badcase**：模型基于工具 JSON `{"temperature": "28°C", "humidity": "60%", "condition": "晴"}` 总结时，额外编造了“风速为 5 公里/小时”） |
| `case_4_fx_rate` | 汇率查询（USD→CNY） | `418 / 849` | `50.77%` | `0` | `COMPLETED` → 准确返回 `1美元 = 7.21人民币` |
| `case_5_malformed_json_rollback` | 畸形 JSON 故障注入 | `433 / 869` | `50.17%` | `1` | `COMPLETED` → 触发 `MALFORMED_JSON` 分类、$O(1)$ 回滚并重采样成功算出 `2048` |
| `case_6_dead_loop_guard` | 重复调用死循环注入 | `402 / 777` | `48.26%` | `0` | `DEAD_LOOP_ABORTED` → 滑动窗口连续 2 次签名命中（`19bb56709a09`），第 2 轮耗时 `14.16 ms` 安全熔断 |

---

## 6. 原始证据索引

- CUDA 9 项验收报告：[static_cache_verification.json](static_cache_verification.json)
- CPU 9 项验收报告：[static_cache_verification_cpu.json](static_cache_verification_cpu.json)
- CUDA 单轮基准工作负载与对照：[workload.json](workload.json) | [baseline_dynamic_cache.json](baseline_dynamic_cache.json) | [modified_static_cache.json](modified_static_cache.json)
- CUDA 多轮 Agent 前缀复用对照：[modified_agent_multiturn_cache.json](modified_agent_multiturn_cache.json)
- CPU 基准对照：[cpu_bench/baseline_dynamic_cache.json](cpu_bench/baseline_dynamic_cache.json) | [cpu_bench/modified_static_cache.json](cpu_bench/modified_static_cache.json) | [cpu_bench/modified_agent_multiturn_cache.json](cpu_bench/modified_agent_multiturn_cache.json)
- Agent 护栏运行轨迹：[agent_harness_traces.jsonl](agent_harness_traces.jsonl)
