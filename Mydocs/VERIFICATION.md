# MiniMind 实验材料验证范围

日期：2026-10-27，Asia/Shanghai。验证对象是本次新增的练习工具和文档，学生填空保留未完成状态。

## 已执行检查

环境：Windows，`D:\miniconda\envs\minimind\python.exe`，Python 3.10.21、PyTorch 2.14.0+cpu、Transformers 4.57.6。硬件可见 RTX 4060 8188 MiB，但当前解释器不能使用 CUDA。

| 检查 | 结果 | 证据 |
|---|---|---|
| 验收器 `--self-test` | 7 组参考实现通过，10 种故意错误被拒绝 | [验收器日志](labs/HARNESS_VERIFICATION.txt) |
| 学生 `--lab all` | 0/7，全部 NOT_IMPLEMENTED，预期失败 | [验收器日志](labs/HARNESS_VERIFICATION.txt) |
| 学生 `--lab loss` | 0/1，NOT_IMPLEMENTED，预期失败 | [验收器日志](labs/HARNESS_VERIFICATION.txt) |
| 真实模型 CPU manual 数值验证 | 四种输入划分及因果性检查通过 | [原始 JSON](labs/verification/probe_manual_cpu.json) |
| 真实模型 CPU SDPA 数值验证 | 四种输入划分及因果性检查通过 | [原始 JSON](labs/verification/probe_sdpa_cpu.json) |
| CPU forward benchmark 冒烟运行 | 两条件各 2 次预热、5 次记录，JSON 成功输出 | [原始 JSON](labs/verification/probe_bench_cpu.json) |
| CUDA 不可用时的行为 | 给出明确错误并退出，没有静默改成 CPU 测量 | `probe_model.py --mode verify --device cuda` |

CPU 数值验证使用本仓库模型代码、随机初始化小配置、float32、无 padding、batch=2、长度13。四种划分为整段、12+1、逐 token、3+2+8。缓存为 13312 字节，与公式相符；缓存对照的最大绝对误差不超过约 2.4e-7。

benchmark 冒烟使用 batch=1、prompt=32、预测步数=8、单 CPU 线程和随机小模型。它检验计时记录链路能运行，结果保留为工具交付证据，不作为用户已完成的实验或 GPU 性能结论。

数值探针与 benchmark JSON 记录了 Python 路径、软件版本、代码 hash、权重 hash、配置和输入 token IDs/hash。后续改变代码或配置后应生成自己的结果文件，保留原始交付记录。

## 尚需学习者完成

- `student_ops.py` 的 7 个函数，其中 KD/DPO/GRPO 为选修。
- Lab02 的独立 attention/RoPE 实现与错误注入。
- Lab03 在示例范围外的独立扩展和错误定位。
- Lab05 的大 batch/累积/保存恢复实验。
- Lab06 的真实模型适配器更新与保存合并验证。
- GPU 数值和性能试验、真实权重下的行为与边界检查。
- 预分配 KV Cache 或训练恢复的个人改造，以及正式项目报告。

这里没有执行完整训练、安装 CUDA 环境、测量服务吞吐或完成个人项目。判断学习完成度应看自己的实现、运行结果和解释。
