# MiniMind 预分配静态 KV Cache 与多轮 Agent Tool-Call 运行时（`myfile/infra`）

本目录在保留原仓库 `model/model_minimind.py` 不被改写（确保已有实验室 SHA-256 校验基线完整）的前提下，完成了 **Lab07 预分配静态 KV Cache** 的全套工程实现，并将其接入 **多轮 Agent Tool-Call 运行时与安全护栏系统**，构成可直接用于大模型/Agent 研发岗位面试的完整双轮驱动项目。

---

## 目录结构

| 文件 | 作用 |
| --- | --- |
| [cache_impl.py](cache_impl.py) | 实现单层 `LayerKVCache`、多层 `StaticKVCache`（支持原地写入 `append`、O(1) `rollback_to`、`reset` 复用及字节统计）与无侵入式挂载函数 `enable_static_kv_cache(model)`，并修复带历史多 token chunk（如 Agent Tool Observation）的局部因果掩码问题。 |
| [runtime_utils.py](runtime_utils.py) | 统一加载 `minimind-3`（64M Dense, L=8, H=768, Hkv=4）`model.safetensors` 权重与跨版本兼容 Tokenizer（自动兼容 `tokenizers 0.19.x` 与 `0.22.x`），提供对齐 `trainer/train_agent.py` 的边界标记切片函数 `compute_observation_delta_ids`。 |
| [check_cache.py](check_cache.py) | 9 项自动化数值一致性与边界条件验收脚本（含 prefill、单 token decode、多 token chunk 历史掩码与未来隔离、batch 隔离、容量写满、溢出原子性拒绝、reset 复用、GQA 头映射、Agent 多轮前缀复用 + O(1) 回滚），输出 JSON 报告至 `Mydocs/records/`。 |
| [benchmark_cache.py](benchmark_cache.py) | 同条件对照组基准测试：1）单轮动态 `torch.cat` vs 预分配 `StaticKVCache` 延迟/吞吐/显存对照；2）基于真实 `minimind-3` 权重的 3 轮 Agent Tool-Call 前缀复用与重试回滚对照。 |
| [agent_toolcall_harness.py](agent_toolcall_harness.py) | 可独立运行的 MiniMind 多轮 Agent Tool-Call 运行时与安全护栏评测脚手架，集成增量 Observation 前向、Schema 参数校验、错误分类与 O(1) KV 回滚重试、滑动窗口死循环检测及 JSONL Trace 持久化。 |

---

## 复现与验证命令

### 1. 基础单层缓冲接口冒烟测试（CPU）

```powershell
& 'D:\miniconda\envs\minimind\python.exe' 'D:\project\Myminimind\myfile\infra\cache_impl.py'
```

预期输出：

```text
K buffer shape: (1, 8, 2, 4)
V buffer shape: (1, 8, 2, 4)
capacity: 8
valid_length: 0
```

### 2. 9 项数值与边界条件验收（CUDA & CPU）

```powershell
& 'D:\miniconda\envs\minimind-cuda-lab\Scripts\python.exe' 'D:\project\Myminimind\myfile\infra\check_cache.py' --device cuda
& 'D:\miniconda\envs\minimind\python.exe' 'D:\project\Myminimind\myfile\infra\check_cache.py' --device cpu --output 'D:\project\Myminimind\Mydocs\records\static_cache_verification_cpu.json'
```

### 3. 单轮推理与多轮 Agent 前缀 KV 复用性能对照（CUDA）

```powershell
& 'D:\miniconda\envs\minimind-cuda-lab\Scripts\python.exe' 'D:\project\Myminimind\myfile\infra\benchmark_cache.py' --device cuda
```

产出文件：
- `Mydocs/records/workload.json`
- `Mydocs/records/baseline_dynamic_cache.json`
- `Mydocs/records/modified_static_cache.json`
- `Mydocs/records/modified_agent_multiturn_cache.json`

### 4. 多轮 Agent Tool-Call 护栏自动化评测与 Trace 采集（CUDA）

```powershell
& 'D:\miniconda\envs\minimind-cuda-lab\Scripts\python.exe' 'D:\project\Myminimind\myfile\infra\agent_toolcall_harness.py' --auto-eval --device cuda
```

产出文件：
- `Mydocs/records/agent_harness_traces.jsonl`

---

## 实验结论与设计记录

完整的实验设计、数值误差记录、RTX 4060 / CPU 实测性能对照、多轮 Agent 前缀复用节省比例以及面试问答要点，见：[实验报告与复盘](../../Mydocs/records/report.md)。
