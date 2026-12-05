# MiniMind AI Infra 巩固实验

你已经学完阶段 0–7。这一轮的目标是：合上笔记后能写出关键计算，遇到错误能构造反例，讨论性能时能给出测量口径。完成后继续学习 nano-vllm 的调度、分页缓存和并行执行。

按 2026-10-30 的学习偏好调整，当前主线为：Lab01 核心收尾 → Lab02 → Lab03 → Lab04 → Lab07 的一个个人项目。Lab00 已完成摸底与讲解，不再重复整组复测；Lab05、Lab06 在个人项目需要训练工程或 LoRA 时选做，Lab08 当前省略。后续以 AI Infra 核心能力和衔接 nano-vllm 为重点。

源码基线：`de9bcba6846aaba60c775fdcf3487f31705f809c`，核对日期 2026-10-27。原有阶段笔记用于查阅，本册的实验验收重新从未完成开始。

## 怎么练才算学会

先明确一个核心问题，再完成最小实现或实验，最后验证结果并解释关键结论。复测只检查影响正确性或性能判断的核心能力；非关键实验直接省略。同类问题已经验证过就继续推进，不再固定安排隔日复写、多轮数字替换或逐行口述。

切片、API 拼写等细节在阻碍当前实验时直接讲清并修正。只有关键概念仍不清楚或验证失败时补一个针对性例子；不要求每个 Lab 都制造全部错误。保留代码、关键检查输出和简短结论，区分独立完成、提示后完成与教师示例即可。

| 级别 | 实际能力 | 下一步 |
|---|---|---|
| 0 | 看答案觉得懂，合上写不出 | 针对当前核心问题补一个例子 |
| 1 | 能解释概念 | 写一个最小例子 |
| 2 | 能独立实现并通过验收 | 解释关键结论，然后进入下一项 |
| 3 | 能定位错误、测量并解释边界 | 整理为项目证据 |

日常推进以核心实现通过验证、能解释关键流程为准，提示后完成的内容照实记录；不为补齐所有扩展题停留。KV Cache 的数值一致性、缓存容量和性能测量口径属于必须验证的核心内容。用于简历的个人项目仍需自己的改动、正确性证据和实测结果。面试题配套见 [INTERVIEW_PRACTICE.md](INTERVIEW_PRACTICE.md)。

## 环境与目录

当前机器有 RTX 4060，显存约 8GB。2026-10-27 检查到 `D:\miniconda\envs\minimind\python.exe` 是 Python 3.10.21、PyTorch 2.14.0+cpu、Transformers 4.57.6，`torch.cuda.is_available()` 为 False。硬件有 GPU 不代表当前解释器可使用 CUDA。

先用这个环境完成 CPU 主线。后续 GPU 实验需要另行准备兼容的 CUDA 版 PyTorch；本册没有替你改动环境。8GB 配置先从 batch=1、短序列开始，实际峰值以测量为准。

所有 PowerShell 命令在仓库根目录执行：

```powershell
Set-Location D:\project\Myminimind
$labPython = 'D:\miniconda\envs\minimind\python.exe'
& $labPython -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
& $labPython .\Mydocs\labs\check_lab.py --self-test
& $labPython .\Mydocs\labs\check_lab.py --lab loss
```

最后一条初次显示 `NOT_IMPLEMENTED` 并返回非零退出码是预期行为：你还没有填写 [student_ops.py](labs/student_ops.py)。`--self-test` 检验的是验收器，不代表你完成了实验。详细函数契约见 [labs/README.md](labs/README.md)。

| 文件 | 用途 |
|---|---|
| [student_ops.py](labs/student_ops.py) | 需要你填写的 7 个数学函数 |
| [check_lab.py](labs/check_lab.py) | 对应的正确性和边界验收 |
| [probe_model.py](labs/probe_model.py) | 可运行的真实模型数值探针与计时起点 |
| [PORTFOLIO_PLAN.md](PORTFOLIO_PLAN.md) | 个人改造、实验报告和简历要求 |
| [LAB_RECORD_TEMPLATE.md](LAB_RECORD_TEMPLATE.md) | 每个实验复制一份填写 |
| [VERIFICATION.md](VERIFICATION.md) | 本次工具实际验证的范围 |

自己的新实现建议放在 `myfile/infra/`，结果放在 `Mydocs/records/`，避免覆盖早先的练习。

## 路线与优先级

| Lab | 任务 | 投入参考 | 执行位置 | 验收产物 |
|---|---|---:|---|---|
| 00 | 闭卷诊断和张量图 | 1 小时 | 纸笔、CPU | 一页调用链与薄弱点 |
| 01 | Shift、mask 与 loss | 3 小时 | CPU | 手算、两个函数、SFT token 表 |
| 02 | Attention、RoPE 与 GQA | 4 小时 | CPU | 算子对照、未来信息反例 |
| 03 | KV Cache 正确性和容量 | 4 小时 | CPU | 分段数值对照、缓存容量表 |
| 04 | Prefill 与 decode 测量 | 4 小时 | CPU 起步、GPU 正式测量 | 固定输入、原始 JSON、口径说明 |
| 05 | 梯度累积与 checkpoint | 4 小时 | CPU | 梯度对照、尾组和保存反例 |
| 06 | LoRA 的训练和合并 | 2 小时 | CPU | 参数量、梯度、合并误差 |
| 07 | 个人工程项目 | 8–12 小时 | CPU 正确性、GPU 性能 | 独立改动、报告、答辩 |
| 08 选修 | KD、DPO、GRPO 最小计算 | 3–5 小时 | CPU | 三个函数、方法对照 |

当前安排：00 已摸底；01 核心收尾，剩余反例与闭卷复测转为选做；02、03、04 是重点；07 选择一个个人改动。05、06 按后续项目需要选做；08 当前省略。上表时长是完整题目集的参考，不是当前主线的强制投入。

下面各 Lab 的详细题目保留作参考。实际教学遵循本页的核心优先规则，按关键验证结果收尾，不把选做题重新当作通关门槛。

## Lab00 闭卷诊断

先限时 30 分钟，不打开旧笔记，回答下面六项。

1. 画出 `input_ids → embedding → block → norm → lm_head → logits`，写出关键 shape。
2. 输入 5 个 token 时，训练用哪 4 行 logits 预测哪 4 个 labels？
3. prompt 长度 P，生成 N 个 token，为什么通常只有 N−1 次后续 decode forward？
4. 写出 KV Cache 字节数公式，逐个解释变量。
5. 为什么 `loss=-100` 这个说法不准确？被设为 `-100` 的到底是什么？
6. 一次 GPU forward 用 `time.time()` 包一下，可能测到了什么？

再用 30 分钟对照源码修正。把“不会”“说得出但写不出”“能写但没测过”分开记录。不要用是否看完 Stage7 衡量这一轮是否完成。

**验收：**能从真实函数名讲出两条链：一次带 labels 的训练 forward；一次缓存式生成。记录自己的初始分数，不必追求一次全对。

## Lab01 Shift 和监督范围

**要解决的问题：**你能否证明模型学的是下一个 token，并指出究竟在哪些位置产生训练信号？

**当前进展（2026-10-30）：**loss/mask 两函数检查通过，错位反例已复现，SFT 标签和截断边界已观察。核心收尾，进入 Lab02；剩余分母反例、多轮对话扩展和反复闭卷复写转为选做。提示依赖与具体结果见 [Lab01 记录](records/Lab01_2026-10-28.md)。

源码：[模型 forward](../model/model_minimind.py)、[PretrainDataset 与 SFTDataset](../dataset/lm_dataset.py)。你之前的 [verify_loss.py](../myfile/verify_loss.py) 可在完成第一遍后作为对照。

### 动手顺序

1. 手写 `input_ids=[10,20,30,40,50]`，`labels=[-100,-100,30,40,50]`。列出每个预测位置、目标 token、是否计分。有效的预测行是 1、2、3，不是 2、3、4。
2. 在 `student_ops.py` 实现 `causal_lm_loss`，输入 `[B,T,V]` 与 `[B,T]`，内部 shift 一次，忽略 `-100`。全无有效目标时按练习契约报错，避免悄悄得到 NaN。
3. 实现 `masked_token_mean`。用有效 token 数不同的两条样本，比较“全体有效 token 的平均”与“先每条求均值再平均”。解释为什么两者可能不等。
4. 用本地 tokenizer 把一段两轮对话展开，标出 role header、assistant 正文、结束符。打印 `position / token_id / decoded_piece / label / supervised`，并在 shift 后再数一次有效目标。
5. 造三种边界：只有用户消息；截断到 assistant header 中间；截断到 assistant 回答中间。先预测标签覆盖范围，再调用 `SFTDataset.generate_labels` 检查。

检查命令：

```powershell
& $labPython .\Mydocs\labs\check_lab.py --lab loss
& $labPython .\Mydocs\labs\check_lab.py --lab mask
```

### 真实代码需要注意什么

预训练/SFT 的 dataset 返回同长 `input_ids`、`labels`，shift 在模型 `forward` 中做。DPO 的 dataset 则已经返回 `x[:-1]`、`y[1:]`，不可再照搬一次 shift。

SFT 包含 assistant 回答及所匹配的结束序列；不能把“只算 answer”理解成结束标记完全不参与。`pre_processing_chat` 会随机加 system，`post_processing_chat` 会随机移除空 thinking 段。做 mask 对照时，先固定渲染后的文本/token IDs，再分别构造 labels；只固定一次随机种子却反复取样，不一定得到相同文本。

### 故意制造的错误

把模型输入和 labels 同位置比较一次；把 prompt 位置也计入 loss 一次；用全部位置数而不是有效位置数作分母一次。每个错误都要有一个能失败的样本。

**验收：**数值与 PyTorch 参考一致；三个边界能解释；能说明 prompt 虽然没有直接监督目标，仍会通过回答位置对上下文的依赖影响梯度。不能用“prompt 不算 loss，所以 prompt 完全没梯度”作结论。

**面试追问：**所有 labels 都是 `-100` 时怎么办？多轮对话训练所有 assistant 回答还是只训练最后一轮？项目代码怎样决定？

## Lab02 Attention 和位置计算

**要解决的问题：**QKV 不是背出三个字母，而是能把每一步 shape 和可见范围对应到具体元素。

**当前核心范围：**实现一个最小因果 Attention 并做数值对照，验证未来 token 不影响较早输出；结合真实代码理解 GQA 的 Q/KV 头数、缓存形状，以及 RoPE 对 Q/K 的作用。手写全部 RoPE 工具、穷举故障和重复形状题按需选做，不作为进入 Lab03 的额外门槛。

当前动手入口：[lab02_attention.py](labs/lab02_attention.py)，只补两行；运行 [check_lab02.py](labs/check_lab02.py) 验证数值一致性和未来信息隔离。命令见 [实验工具说明](labs/README.md#lab02-最小因果-attention)。

进展（2026-10-30）：学习者在提示修正后通过两项核心检查，GQA/RoPE 要点已讲解，后续进入 Lab03，详见 [Lab02 记录](records/Lab02_2026-10-30.md)。

源码：[Attention、RMSNorm、apply_rotary_pos_emb、repeat_kv](../model/model_minimind.py)。

固定一个小配置：`B=2,T=5,hidden_size=64,Hq=4,Hkv=2,D=16`。先在纸上填写，再用实际张量核对：

| 张量 | 应有形状 |
|---|---|
| block 输入 | `[2,5,64]` |
| 分头后的 Q | `[2,5,4,16]` |
| 分头后的 K/V | `[2,5,2,16]` |
| 缓存中的 K/V | `[2,5,2,16]`，此时尚未 repeat |
| 参与 attention 的 Q/K/V | `[2,4,5,16]` |
| attention scores | `[2,4,5,5]` |

### 动手顺序

1. 在自己的文件中实现纯 PyTorch `softmax(QKᵀ/√D + mask)V`，先用普通多头张量，不混入投影层。
2. 用 `repeat_interleave` 写一个清楚易懂的 GQA 参考，再与项目 `repeat_kv` 对比。给不同 KV head 填不同常数，验证映射顺序。
3. 给两个未来位置改极端数值，验证较早位置输出不变。先关闭 dropout。
4. 独立实现本项目的 RoPE `rotate_half`，注意它配对的是维度前后两半；不要直接把相邻偶奇配对的版本套进去。
5. 在 `rope_scaling=None` 下，检验旋转前后范数，以及位置 `(m,n)` 与 `(m+c,n+c)` 的 Q/K 点积近似相等。
6. 与 `scaled_dot_product_attention` 对照，记录 dtype、atol、rtol 和最大绝对误差。CPU 上调用 SDPA 不能证明运行了 CUDA FlashAttention kernel；后端会根据输入和环境选择，见 [PyTorch SDPA 文档](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html)。

**故意制造的错误：**漏掉 `√D`、把 causal mask 上下三角反过来、GQA 重复顺序错位。要选择能够暴露错误的非对称随机输入，不能全部填 1。

**验收：**算子对照通过；能列出未来信息泄漏的最小反例；能解释 RoPE 作用在 Q/K 而不是 V，且支持构造更长位置并不保证长上下文质量。

**面试追问：**为什么这里还做 q_norm/k_norm？FlashAttention 主要减少了哪些中间数据读写，它是否把精确 attention 的序列长度复杂度自动变成线性？

## Lab03 KV Cache 正确性与容量

**要解决的问题：**相同序列整段输入和分段输入，为什么应该得到一致的 logits？缓存究竟存了多少数据？

**当前核心范围：**直接运行现有探针的一组 CPU/manual 检查，观察四种划分的 logits 一致性与真实缓存容量，再实现一个 `kv_cache_bytes` 函数并解释缓存位置。重写完整推理循环、多配置、多后端与故障注入均按需选做。当前命令和进展见 [Lab03 记录](records/Lab03_2026-10-30.md)。

**进展（2026-11-02）：**学习者已运行探针，四种划分均通过，最大绝对误差约 `2.38e-7`，最终缓存均为 13,312 字节；未来信息隔离检查通过。`kv_cache_bytes` 已实现并提交 1/1 通过结果；缓存位置与分块可见范围完成讲解，进入 Lab04。讲解与学生独立验证的范围详见记录。

### 先运行真实模型探针

```powershell
& $labPython .\Mydocs\labs\probe_model.py --mode verify --backend manual --output .\Mydocs\records\cache_manual.json
& $labPython .\Mydocs\labs\probe_model.py --mode verify --backend sdpa --output .\Mydocs\records\cache_sdpa.json
```

脚本使用本仓库的随机初始化微型 MiniMind，2 层、hidden=64、4 个 Q heads、2 个 KV heads、head_dim=16，不下载权重。它检查整段、最后一 token 分开、逐 token、多个 chunk 四种划分，并检查改变未来 token 不影响前缀。当前复用这一份探针，先运行 manual；不要求另写简化版本或为凑齐后端重复执行。

### 完整实现参考 当前按核心范围选做

1. 固定模型权重与 token IDs，关闭 dropout，用 `eval()` 和 `inference_mode()`。
2. 取得完整 forward 的 logits。把同一序列按 `[3,2,1,4]` 分块，逐次传入返回的 `past_key_values`，拼接输出逐位置比较。
3. 每步记录 cache shape `[B,累计长度,Hkv,D]`、`start_pos` 和本轮 Q/K 长度。不要只比较最后生成的文字。
4. 明确验证 `Q长度>1且有历史cache` 的情况。历史前缀对当前 chunk 全部可见；当前 chunk 内部仍必须因果。
5. 扩展 batch=1/2、序列长短、不同 KV head 数。分别跑 `flash_attn=False/True`，解释为什么 prefill 和 cached forward 可能走不同代码分支。
6. 实现 `kv_cache_bytes` 并运行 `--lab cache`。用真实 tensor 的 `numel()*element_size()` 求和验证公式。

持久 KV 张量字节数为：

```text
2 × 层数 × batch × 已缓存token数 × KV头数 × head_dim × 每元素字节数
```

对 8 层、4 KV heads、head_dim=96、FP16/BF16、batch=1：2048 token 是 24 MiB，32768 token 是 384 MiB。这里 MiB=1024² 字节，只算持久 K/V。参数、scores、临时重复张量和分配器缓存不在其中。

### 最值得练的三道排错题

- 把每个 chunk 的 RoPE 位置都从 0 开始，哪个测试能发现？
- 直接对 `[Q,历史长度+Q]` 做从左上角开始的普通下三角 mask，会错误屏蔽哪些 key？
- 把 `Hq` 写进缓存容量公式，为什么对 GQA 会高估？

在你自己的实验实现中制造错误，再恢复。不要靠不断放大浮点容差让错误实现通过。

**额外边界：**`generate(..., max_new_tokens=N, eos_token_id=None, return_kv=True)` 返回的序列长度为 `P+N`，末尾 cache 长度通常为 `P+N−1`。最后一个预测 token 尚未再送进模型。这个项目的 cache 是 tuple/list 结构，不能假设直接兼容所有 Transformers Cache 对象。

**验收：**至少四种划分数值一致；真实 cache 字节数与公式相等；能独立解释缓存长度、RoPE 偏移和 chunk mask。

**接 nano-vllm：**这里先掌握一个请求的逻辑缓存；后面再研究多个请求的块表、物理槽位、共享与释放。

## Lab04 Prefill 和 decode 性能测量

**要解决的问题：**能否区分正确性、计算耗时、内存容量和服务延迟，并用可复现数据解释差异？

固定 8 层的宽度/batch 对照已完成：H768/B1 与 H256/B16 下，开启缓存的 GPU 总耗时低于单线程 CPU；较小配置仍可能 CPU 更快，B4 的差异与波动接近。方法、正确性证据、全部缓存开关数据及吞吐解释见 [规模对照报告](records/Lab04_scale_sweep_2026-11-02.md)。这两组扩展由学习者主动提出，助手提供脚手架和首轮执行；后续继续针对实际开销做单项定位。

2026-11-02 按学习者提出的深度对照扩展：固定 hidden=64，只改变 2/4/8/16 层，助手已完成 CPU/GPU 和缓存开关测量、正确性核对及绘图。8 层配置仍区别于 hidden=768 的默认模型。实验结果与简历使用边界见 [深度对照报告](records/Lab04_depth_sweep_2026-11-02.md)；个人复现后，围绕证据做一项 profiler 定位与改造，不要求无目的扩大扫描矩阵。

**当前核心范围（2026-11-02）：**先用现有脚本完成一组 CPU/manual、batch=1、prompt=128、预测步数=32 的 cache on/off 对照，理解 prefill、后续 forward 和中位数的口径。多组长度、batch 扫描与 profiler 按结果需要再展开，不要求先刷完整矩阵。学习者本轮已提交数据，原始值与中位数核对完成：后续 forward 约加速 2.36 倍，总 forward 约加速 2.29 倍，详见 [Lab04 记录](records/Lab04_2026-11-02.md)。结果限于本次 CPU 微型模型；核心收尾，下一步 Lab07 个人改造。GPU 测量按改造需要安排。

### 运行一个有明确边界的起点

2026-11-02 GPU 补充：已使用 `minimind-cuda-lab` 的 CUDA PyTorch 完成 GPU 正确性及 CPU/GPU 同环境计时。本次微型模型的 GPU 缓存收益很小，开启缓存的 CPU 反而更快；结果与解释见 [GPU 补充记录](records/Lab04_GPU_2026-11-02.md)。该 venv 的解释器位于 `D:\miniconda\envs\minimind-cuda-lab\Scripts\python.exe`，依赖既有 `timm` 环境，不替换原 CPU 环境。

```powershell
& $labPython .\Mydocs\labs\probe_model.py --mode bench --device cpu --backend manual --batch-size 1 --prompt-len 128 --new-tokens 32 --warmup 3 --repeats 7 --output .\Mydocs\records\forward_p128_n32.json
```

脚本比较 cache on/off。两边权重、固定 token 路径、dtype 相同，都使用 `logits_to_keep=1`；它预先给定后续 token，不执行采样和 EOS 判断。模型很小，测的是 forward 循环，不代表真实聊天质量或生产吞吐。

| 字段 | 精确定义 |
|---|---|
| `prefill_forward_ms` | 第一次完整 prompt forward 的耗时 |
| `post_prefill_forward_mean_ms` | 后续 N−1 次 forward 循环总时间除以 N−1 |
| `prediction_positions_per_s` | `batch*N/总forward时间`，是固定 token 路径下的预测位置吞吐 |
| `cache_tensor_bytes` | 最后一次 forward 后持久 KV tensor 总字节数 |
| `cuda_peak_allocated_bytes` | 该次试验 PyTorch tensor 分配峰值；CPU 时为 null |
| `cuda_peak_reserved_bytes` | 同进程分配器保留显存峰值；会受之前试验影响 |

这些字段不叫服务 TTFT 或流式 TPOT。服务 TTFT 还可能包含排队、分词和传输；采样式生成的逐 token 延迟还包含采样及循环工作。

### 你的对照矩阵

先固定 batch=1、输出步数=32，改变 prompt=32/128/512；再固定 prompt=128，改变 batch=1/2/4。每次只变一个因素。CPU 先练记录方法，CUDA 环境准备好后再测 GPU。

GPU 示例需要换成可用的 CUDA 解释器：

```powershell
& $labPython .\Mydocs\labs\probe_model.py --mode verify --device cuda --dtype float32 --backend manual --output .\Mydocs\records\cuda_verify.json
& $labPython .\Mydocs\labs\probe_model.py --mode bench --device cuda --dtype float32 --batch-size 1 --prompt-len 128 --new-tokens 32 --warmup 5 --repeats 10 --output .\Mydocs\records\cuda_forward.json
```

当前 CPU 解释器执行上面命令会明确拒绝。先完成 GPU 数值检查，再讨论 GPU 性能。

每个条件保留所有原始重复值，报告中位数及波动范围。GPU 测量在计时边界同步，先预热；不要把模型构造/权重加载放进某一侧的 forward 时间。PyTorch 官方的 [benchmark 教程](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html) 解释了预热和 CUDA 同步为何改变测量结果。

### 你的扩展任务

1. 增加每步 cache 长度与每步耗时记录。用于诊断的逐步同步会改变性能，必须与整段计时结果分开。
2. 比较原始 `generate` 与你自己的最小生成循环，明确采样、LM head、tokenizer 是否计入。
3. 输出输入 IDs/hash、代码 hash、权重标识、软件版本、dtype、设备、计时范围。原脚本已经演示基础记录，你需要给自己的扩展加齐记录。
4. 使用 profiler 查一次 `torch.cat`、attention、LM head 的相对开销。profiler 用于定位，不将开启 profiler 的耗时作为正式基准。

**故意制造的错误：**GPU 不同步；cache off 额外计算所有位置 LM head 而另一侧只算最后位置；随机采样导致实际长度不同；把首次冷启动和预热后运行混在一起。

**验收：**能回答“比较了什么、固定了什么、计时包含什么、重复多少次、结论适用于哪里”。没有加速也可以通过，前提是解释有证据。

**接 nano-vllm：**这里还没有多请求排队或调度。之后再把请求生命周期时间戳和系统吞吐加入同一套记录思路。

## Lab05 梯度累积和保存边界

**要解决的问题：**显存不够时把大 batch 拆开，梯度是否仍对应你宣称的目标函数？保存的模型是否是最终更新后的模型？

源码：[train_full_sft.py](../trainer/train_full_sft.py)、[train_pretrain.py](../trainer/train_pretrain.py)、[trainer_utils.py](../trainer/trainer_utils.py)。

### 用最小模型做对照

先用单个 Linear+CE，float32、SGD、固定权重、无 dropout、无梯度裁剪。比较梯度而非只看最终 loss，以免 Adam、裁剪等掩盖归一化差异。

1. 构造 4 个 microbatch，有效目标数分别为 `2,2,2,2`。对照合并大 batch 与累积平均，预期梯度相同。
2. 改成 `1,3,2,6`。如果每个 microbatch 先取 token mean 再除以 4，是否还等于全体 12 个有效 token 的均值？先算每个 token 的权重。
3. 实现按有效 token 总数归一化的单卡版本。你可以先求组内总有效数，也可以对各 microbatch 的 loss sum 反传后在 step 前归一化梯度。避免保留全部计算图来失去节省显存的意义。
4. `accumulation_steps=4`，但本 epoch 只有 2 个 microbatch。核对尾组是否仍除以 4。
5. 在 `optimizer.step()` 前后各保存一次，在新模型中加载并比较固定输入输出。再做“连续两步”与“保存、重载、再做一步”的对照。

### 当前仓库的排查线索

当前训练脚本在 epoch 尾部确实有补做 `optimizer.step()`，不能沿用“尾组完全没更新”的旧判断。但每个 microbatch 的 loss 固定除以 `accumulation_steps`，尾组不足整组时的尺度仍值得验证。有效目标数不一致时，等权 microbatch mean 也不同于全体有效 token mean。

另外，最后一轮循环内的 checkpoint 保存发生在循环结束后的尾组 step 之前；在非累积边界保存时，也不能假定未 step 的梯度被 state_dict 自动记录。把这些现象先做成最小复现，再决定改动，不把源码阅读推测当成已经修好的结果。

训练恢复还涉及 optimizer、scaler、随机数和数据位置。项目保存模型时转换到 half，因此“保存后每一位都完全相同”的严格断点恢复目标需要额外处理保存精度。这个实验先保持 float32 和确定性数据，逐项加入复杂性。

**验收：**三个归一化情形都能解释；正确版本与大 batch 梯度近似一致；能用保存前后输出证明检查点处于哪个更新边界。DDP 的跨 rank token 归一化作为后续选修，不声称已经多卡验证。

**面试追问：**梯度累积减少了哪些内存？为什么没有消除参数和 optimizer states？梯度裁剪应该发生在每个 microbatch 还是一次完整更新前？

## Lab06 LoRA 参数与合并

**要解决的问题：**微调省的是哪些训练状态？适配器怎样变成普通权重，合并前后如何验证？

源码：[model_lora.py](../model/model_lora.py)、[train_lora.py](../trainer/train_lora.py)。

### 动手顺序

1. 实现练习函数 `lora_delta(x,A,B)`。练习采用 `A[in,r]、B[r,out]`，计算 `x@A@B`。源码 `nn.Linear.weight` 使用转置存储：`A.weight[r,in]、B.weight[out,r]`。
2. 让 A 随机、B 为 0，证明初始输出与原模型一致。第一次 backward 检查 A/B 的梯度；A 梯度为零不一定是代码错，B 更新后再看下一步。
3. 冻结主权重并更新一次，确认主权重未变、适配器有变化。不要仅靠打印 `requires_grad` 判断。
4. 手算新增参数 `r*(in+out)`，与真实 `numel()` 对照。打印本版本实际命中的模块名。
5. 在自己的实现里合并 `W + B.weight@A.weight`，比较合并前后的 logits，再检查是否意外重复加了适配器。

```powershell
& $labPython .\Mydocs\labs\check_lab.py --lab lora
```

当前 `apply_lora` 挑选输入输出维度相同的 Linear；默认 Dense 配置主要命中 q_proj/o_proj，不能声称默认训练了所有 Q/K/V/FFN。当前实现也没有单独的 `alpha/r` 缩放，解释本项目时要说清楚。

**验收：**参数量算对；初始输出一致；梯度现象可解释；合并后在相应 dtype 容差下等价。LoRA 不自动消除激活显存，也不自动使部署推理更快。

**接 nano-vllm：**知道静态合并权重与运行时多适配器服务是两个问题；不要把本练习写成已经实现在线多 LoRA 调度。

## Lab07 完成一个能答辩的项目

2026-11-03 当前任务：Lab04 性能实验收尾，进入预分配 KV Cache 实现。第一步只补单层 K/V 分配，入口 [cache_impl.py](../myfile/infra/cache_impl.py)，说明见 [任务 README](../myfile/infra/README.md)，提交与进展见 [Lab07 记录](records/Lab07_2026-11-03.md)。随后完成追加、边界/reset，再接入模型验证；第一步不增加性能实验。

推荐主项目：**MiniMind 推理数值验证与 KV Cache 实验**。先形成自己的验证和计时工具，再做一项独立改造，例如有容量边界检查的预分配 KV Cache。训练工程备选是 Lab05 的 token 归一化和 checkpoint 边界。

具体需求、验收矩阵、报告提纲、简历模板见 [PORTFOLIO_PLAN.md](PORTFOLIO_PLAN.md)。选择一个做到完整，比同时浅做三个更利于面试追问。

交付前用十分钟讲清：原实现怎样工作，你遇到什么问题，为什么这样改，怎样证明没算错，测量结果怎样，有什么代价。

## Lab08 选修 保留算法训练基础

AI Infra 仍需要知道训练系统在计算什么，但当前不必大规模跑强化学习。

| 练习 | 必须验证的现象 | 命令 |
|---|---|---|
| 蒸馏 KD | teacher=student 时 KL≈0；teacher 不更新；mask 不计无效 token；温度和 T² 位置正确 | `--lab kd` |
| DPO | policy=reference 时 loss≈log(2)；增加 chosen 相对优势会降低 loss；极端输入不溢出 | `--lab dpo` |
| GRPO advantage | 按 prompt 分组；相同奖励组为 0；改变另一组不影响本组；无 NaN | `--lab grpo` |

本版本 DPO 对有效 token log-prob 求和；GRPO 用 `std(unbiased=False)+1e-4`，默认 loss 分支是 CISPO，经典 clipped GRPO 需选择 `loss_type=grpo`。KD 的教师和学生必须有相同 token ID 语义；截取 logits 的词表维度不自动保证这一点。

完成后能用一张表区分 SFT/DPO/PPO/GRPO 的数据、模型副本、是否在线采样、是否有 critic，即达到此阶段的基础要求。八股答案不能替代你实际没有做过的 PPO/GRPO 训练经历。

## 三周安排与下一步

| 时间 | 安排 | 验收 |
|---|---|---|
| 第 1 周 | Lab00–03，先完成 loss/mask，再完成 attention/cache | 不看笔记写 shift 和 cache 公式；自己复现数值等价 |
| 第 2 周 | Lab04–06，正式记录测量口径，检查训练和 LoRA | 一份性能记录、一份梯度反例、一份合并验证 |
| 第 3 周 | Lab07，完成改造与报告，再做模拟面试 | 自己的 patch、原始结果、十分钟项目答辩 |

今天只做三件事：运行验收器自测；独立完成 `causal_lm_loss` 和 `masked_token_mean`；记录一次故意写错 shift 后的失败。做完后把代码、命令和输出用于讨论，比泛问“我掌握了吗”更容易定位问题。

完成 01–04 后即可开始 nano-vllm，不必等选修 RL 全部做完。迁移时沿这条线走：MiniMind 的 tensor/cache 正确性 → nano-vllm 的请求状态与调度 → 分页缓存 → GPU 执行与性能 → 一个独立系统改造。
