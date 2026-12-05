# MiniMind CPU 填空实验

这里提供 7 个数学运算练习，以及单独的 Lab02 最小 Attention 实验。它们是上层 [巩固实验指南](../LAB_GUIDE.md) 的练习工具，不需要模型权重、语料下载、CUDA 或额外安装依赖；填空环境只需 Python 和 PyTorch。按当前核心优先路线推进，LoRA、蒸馏及偏好优化按需要选做。

## Lab02 最小因果 Attention

打开 [lab02_attention.py](lab02_attention.py)，只补全 `masked_scores` 和 `weights` 两行。Q/K/V 的投影、分头及 GQA、RoPE 留到后续源码串讲；本次输入已经是 `[B,H,T,D]`，计算完整序列的因果 Attention。

```powershell
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab02.py
```

检查仅包含两项：与 PyTorch SDPA 的因果结果对照；修改未来位置 2、3 后，较早位置 0、1 的输出保持不变。使用 CPU float64、无 dropout，容差 `atol=1e-9, rtol=1e-7`。这是算子正确性实验，不测量 GPU 性能或验证缓存生成。

`check_lab02.py --self-test` 仅检查验收器能接受参考结果、拒绝漏 mask 与错误 softmax 维度，不计为学生通过。本轮不要求反复复写或逐个制造错误。

## 开始方法

在仓库根目录运行以下 PowerShell 命令。当前已确认可用的解释器是 `D:\miniconda\envs\minimind\python.exe`。

```powershell
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab.py --self-test
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab.py --lab loss
```

第一条命令检查验收器本身；`HARNESS_OK` 不代表你完成了实验。尚未填空的函数会显示 `NOT_IMPLEMENTED`，进程退出码为 1；已有实现则正常验收。打开 [student_ops.py](student_ops.py)，只完成当前任务对应函数，再运行同一命令。该组全部通过时返回 `PASS`、退出码 0。

先按当前任务完成核心实现，API 可查，卡住时直接围绕关键步骤讲解。验收器中的参考计算主要用于排错；本轮不固定要求先闭卷或等待一定时间才请求提示。

## 使用单独文件独立复写

`--student` 可以指定另一份 Python 实现文件；省略时仍检查验收器同目录的 `student_ops.py`。指定相对路径时，按运行命令时的工作目录解析。

2026-10-30 的 Lab01 复测文件是 [lab01_retest_2026-10-30.py](lab01_retest_2026-10-30.py)。先完成 `causal_lm_loss`，再完成 `masked_token_mean`。在仓库根目录运行：

```powershell
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab.py --student Mydocs/labs/lab01_retest_2026-10-30.py --lab loss
```

第一项通过后，将 `--lab loss` 换成 `--lab mask` 检查第二项。文件起初只有函数契约与 TODO，`NOT_IMPLEMENTED` 表示对应函数尚未完成。第一次尝试先不看旧实现，保留自己的代码与检查结果，卡住后再请求提示。

## 函数契约与验收重点

| `--lab` | 函数与输入 | 输出与契约 | 主要错误探针 |
|---|---|---|---|
| `loss` | `causal_lm_loss(logits[B,T,V], labels[B,T])` | 内部 shift 一次；忽略 `-100`；全局有效目标 CE 均值；无有效目标抛 `ValueError` | 不 shift、重复 shift、分母错误、忽略位置梯度、最后一步 logits 误参与 |
| `mask` | `masked_token_mean(values, mask)`，同形状 bool mask | 所有有效 token 的标量均值；全空抛 `ValueError` | 乘 mask 后直接 `.mean()`、逐序列等权平均、屏蔽处仍有梯度 |
| `cache` | `kv_cache_bytes(batch,layers,seq_len,kv_heads,head_dim,bytes_per_element)` | Python `int` 字节数；输入为正整数，`seq_len` 可为 0 | 漏掉 V、把 query heads 当 KV heads、忽略 dtype/batch/长度 |
| `lora` | `lora_delta(x[...,in], A[in,r], B[r,out])` | 低秩分支增量，不附加缩放；保持梯度 | 转置和矩阵方向错误、合并不等价、B 零初始化时梯度判断错误 |
| `kd` | `kd_loss(student[B,T,V], teacher[B,T,V], mask[B,T], temperature)` | 已对齐，不再 shift；有效 token 的 `KL(teacher‖student)` 均值乘 `T²`；teacher 无梯度；温度非正或全空 mask 抛 `ValueError` | KL 方向、遗漏温度补偿、把词表维也平均、教师被训练、忽略 mask |
| `dpo` | `dpo_loss(policy_chosen[N], policy_rejected[N], ref_chosen[N], ref_rejected[N], beta)` | 已按 token 求和的序列 logp；稳定的平均 DPO loss；`beta<=0` 抛 `ValueError` | 符号反了、reference 项遗漏、极端数值溢出 |
| `grpo` | `group_advantages(rewards[B*G], group_size=G, eps=1e-4)` | 相邻 G 个为一组，使用 `std(unbiased=False)`，分母 `std+eps`，常数组为 0；G≥2 且长度整除，eps>0 | 跨 prompt 混组、误用样本 std、常数组 NaN、eps 放错位置 |

验收器使用 CPU float64 小张量，验证数值、梯度或边界；它不衡量真实模型质量，也不证明你已经掌握完整训练流程。`cache` 使用有效输入，非法输入校验可作为扩展。

### 与仓库的对应关系

- `loss` 对应 [MiniMindForCausalLM.forward](../../model/model_minimind.py)，本练习额外要求无有效目标时明确报错，避免把 NaN 当正常训练值。
- `mask` 是训练诊断用的全局 token 平均工具。不要把它不加判断地替换进所有目标：当前 GRPO 会先按每条 completion 的有效长度归一化，再对 completion 平均。
- `cache` 对应 `Attention` 在 `repeat_kv` 之前保存的 K/V；不含模型权重、attention 临时张量、分配器碎片，也不是整个进程的显存。
- `lora` 的 A、B 是 [model_lora.py](../../model/model_lora.py) 中 `A.weight.T` 和 `B.weight.T`。源码 `nn.Linear` 的权重形状为 `[r,in]` 与 `[out,r]`，合并权重用 `B.weight @ A.weight`。本练习是等价的行向量写法。
- `kd` 对应 [train_distillation.py](../../trainer/train_distillation.py) 过滤有效 token 后计算的蒸馏项。本练习不包含 hard-label CE，也不允许词表语义不一致。
- `dpo` 对应 [train_dpo.py](../../trainer/train_dpo.py)。当前实现是 masked token logp **求和**，不是求平均；本函数接收求和后的四个向量，token 选择和配对需在上层实验中检验。
- `grpo` 对应 [train_grpo.py](../../trainer/train_grpo.py) 的总体标准差与 `1e-4` 稳定项。G≥2 是本练习的输入约束，用于确保有组内比较；完整 GRPO 还包含 rollout、completion mask、ratio、clip 与 KL。

## 推荐顺序与记录

先按 `loss → mask → cache → lora` 完成主线，再连接真实模型的缓存验证和性能测量；`kd → dpo → grpo` 可在后续补做。每题保留第一次错误、失败输出、修复解释和通过输出，记录在 [实验记录模板](experiment_record.md) 的副本里。

```powershell
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab.py --lab mask
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab.py --lab cache
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab.py --lab lora
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab.py --lab kd
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab.py --lab dpo
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab.py --lab grpo
& 'D:\miniconda\envs\minimind\python.exe' Mydocs/labs/check_lab.py --lab all
```

核心检查通过后，解释它与模型流程的关系，再继续下一项；按 2026-10-30 的偏好，不统一安排隔日复写，也不要求为凑齐 7/7 完成选修函数。简历项目仍需真实改动、实验报告和可复现结果。

## 连接真实模型

[probe_model.py](probe_model.py) 提供真实 MiniMind 代码的缓存一致性和微型计时起点，需要仓库模型依赖。先做 `--mode verify`，理解完整前缀前向与增量前向的数值和 shape，再尝试 `--mode bench`。可调参数包括 `--device cpu|cuda`、`--backend manual|sdpa`、`--prompt-len`、`--new-tokens`、`--repeats`、`--warmup` 和 JSON 路径 `--output`；具体命令与指标口径以 [实验指南](../LAB_GUIDE.md) 为准。CPU 计时不能写成 GPU 性能收益，随机小模型的验证也不能代表真实权重的生成质量。

## 改变模型深度的 CPU/GPU 对照

`probe_model.py --layers N` 可设置 Decoder Block 数，默认仍为 2；隐藏维度仍为 64、Q/KV heads 为 4/2。设置 8 层并不同时切换到项目默认的 hidden=768 模型。

[run_depth_sweep.py](run_depth_sweep.py) 使用当前解释器依次运行 2/4/8/16 层的 CPU、CUDA 正确性和性能对照，保持输入、模型宽度、精度和计时口径相同。需要可用 CUDA；正式计时顺序执行，避免 CPU/GPU 两组测试互相争用主机。原始 JSON、汇总 JSON/CSV 均保存到指定目录。

```powershell
& 'D:\miniconda\envs\minimind-cuda-lab\Scripts\python.exe' 'D:\project\Myminimind\Mydocs\labs\run_depth_sweep.py' --output-dir 'D:\project\Myminimind\Mydocs\records\my_depth_sweep'
& 'D:\miniconda\envs\minimind-cuda-lab\Scripts\python.exe' 'D:\project\Myminimind\Mydocs\labs\plot_depth_sweep.py' 'D:\project\Myminimind\Mydocs\records\my_depth_sweep\summary.json'
```

第二条命令需要 matplotlib，仅从已有数据绘图，不重跑实验。当前 GPU venv 复用既有 timm 环境；环境说明和首轮实测见 [深度对照报告](../records/Lab04_depth_sweep_2026-11-02.md)。这是助手提供的脚手架和首轮测量，后续个人复现、分析及修改贡献应据实记录。

## 固定层数，改变隐藏维度或 batch

`probe_model.py --hidden-size H` 固定 Q/KV 头数为 4/2，令每头维度为 `H/4`、FFN 中间维度为 `2H`，要求 H 为正且是 8 的倍数。默认 H=64，既有小模型设置保持兼容。参数与结果的元数据记录实际宽度、参数量和 float32 矩阵精度设置。

[run_scale_sweep.py](run_scale_sweep.py) 默认固定 8 层：宽度组为 H=64/256/768、batch=1；batch 组为 H=256、batch=1/4/16。共享的 H256/B1 配置只测一次。每个配置先分别验证 CPU/GPU 缓存计算，再顺序计时两种设备和缓存开关，保留原始值、JSON 与 CSV。参见 [实验报告](../records/Lab04_scale_sweep_2026-11-02.md)。

```powershell
& 'D:\miniconda\envs\minimind-cuda-lab\Scripts\python.exe' 'D:\project\Myminimind\Mydocs\labs\run_scale_sweep.py' --output-dir 'D:\project\Myminimind\Mydocs\records\my_scale_sweep'
& 'D:\miniconda\envs\minimind-cuda-lab\Scripts\python.exe' 'D:\project\Myminimind\Mydocs\labs\plot_scale_sweep.py' 'D:\project\Myminimind\Mydocs\records\my_scale_sweep\summary.json'
```

绘图需要 matplotlib，仅使用保存的数据；加 `--cached-only` 可生成只显示开启缓存的图。H768 仍是本实验的随机模型，其 Q/KV 头数、FFN 比例、词表等与项目默认训练模型可能不同，不将其等同于真实权重推理。

## Nsight 时间线与占比

[profile_forward.py](profile_forward.py) 可运行普通基线或作为 Nsight Systems 的 NVTX/cudaProfilerApi 采集目标；[analyze_forward_trace.py](analyze_forward_trace.py) 读取 Nsight SQLite，在 trial 窗口内分别统计主线程 API 分类与 GPU 活动区间并集；[plot_forward_profile.py](plot_forward_profile.py) 将两个互相重叠的视角分开绘图。

本次 L8/H64/B1、cache on 的采集方法、原始 trace、验证与复现命令见 [时间占比报告](../records/Lab04_profile_2026-11-02.md)。普通基线与采集运行要分开；kernel 时长包含算术和内部显存访问，显式 memcpy 不是全部访存。不能把主线程与 GPU 百分比拼成互斥的四块时间。

## 验收器自检范围

`--self-test` 运行 7 组参考实现，并故意注入 10 种错误，确认验收器能拒绝它们。参考实现仅服务于验收器验证，学生文件交付时保留 TODO；自检结果不能填写为学生学习成绩。

已有验证记录见 [HARNESS_VERIFICATION.txt](HARNESS_VERIFICATION.txt)。该记录只涵盖 CPU 运算验收工具，不包含 MiniMind 训练、GPU 性能或真实任务准确率。
