# MiniMind 学习计划

> 适用人群：有深度学习基础、熟悉 PyTorch 和 Transformer（如 BERT/ViT 的 encoder 结构），但对大语言模型（LLM）本身不了解的学习者。
>
> 目标：借助 MiniMind 这套从零实现、代码精简的 LLM 项目，补齐语言模型的核心知识，打通「预训练 → SFT → 强化学习对齐」的完整链路。

---

## 前置背景：你已有的基础 vs 需要补齐的缺口

你熟悉 PyTorch 和 Transformer 的 encoder（BERT / ViT），但 LLM 是 **Decoder-Only 自回归** 模型，需要补齐的核心概念包括：

- **自回归生成 / next-token prediction / teacher forcing**
- **Tokenizer（BPE）**、vocab、special tokens
- **预训练 → SFT → RL 的三阶段训练范式**（区别于单一监督任务）
- **现代 LLM 的推理优化**：KV Cache、RoPE、GQA、SwiGLU
- **解码策略**：temperature / top-p / top-k / repetition penalty

> 核心代码集中在 `model/model_minimind.py`（约 19KB，实现完整 GPT 风格模型），训练脚本在 `trainer/` 目录下每阶段一个文件，非常适合逐文件精读。

---

## 学习路线总览

```
阶段0 跑通推理 ──> 阶段1 精读模型结构 ──> 阶段2 Tokenizer ──> 阶段3 预训练
                                        (核心)                     (核心)
                                                                      │
阶段7 强化学习对齐 <── 阶段6 LoRA/蒸馏 <── 阶段5 SFT <── 阶段4 推理与解码
   (进阶可选)
```

---

## 阶段 0：跑通一次推理（1 天）✅ 已完成

**目标**：先看效果、建立全局观，不要一上来就啃代码。

- 按 README「快速开始」章节下载 `minimind-3` 权重，跑 CLI 推理（`scripts/chat_api.py`）。
- 动手：换成自己的 prompt，观察输出，体会「续写」与「问答」的区别。

**检验标准**：能成功跑出模型输出，并能用一句话说出「大模型本质上在做什么」。 ✅

> 完成记录：已跑通 `minimind-3` CLI 推理（`eval_llm.py --load_from ./minimind-3`），并验证自定义 prompt 输出。一句话：大模型本质是自回归的「下一个 token 预测器」，所有任务（续写/问答/翻译/写代码）都是同一个"续写"；问答 = 在 chat template 格式下续写答案。

---

## 阶段 1：精读模型结构（2–3 天）⭐ 核心 ✅ 已完成

> 保姆级笔记见 [`Stage1.md`](./Stage1.md)，按类逐个击破，含「不看代码画出数据流」的终极检验与动手练习。

**文件**：`model/model_minimind.py`

> 这是整个项目的地基，建议逐行阅读。按以下顺序，每个类对应一个 LLM 关键概念。

| 类 / 函数 | LLM 概念 | 要搞懂的问题 | 进度 |
|---|---|---|---|
| `MiniMindConfig` | 超参组织 | d_model、n_layers、q_heads/kv_heads 如何决定模型 | ✅ |
| `RMSNorm` | Pre-Norm 层归一化 | 为什么 LLM 用 RMSNorm 而非 LayerNorm | ✅ |
| `precompute_freqs_cis` / `apply_rotary_pos_emb` | RoPE 旋转位置编码 | 相对位置信息如何编码，为何支持长度外推 | ✅ |
| `repeat_kv` | GQA（分组查询注意力） | 为何 kv_heads < q_heads 能省显存 | ✅ |
| `Attention` | 因果注意力 + KV Cache | `past_key_value` 与 `attention_mask` 的作用 | ✅ |
| `FeedForward` | SwiGLU | 与标准 FFN 的差异 | ✅ |
| `MOEFeedForward` | MoE（稀疏专家） | top-1 routing 如何计算 | ⏭️ 可选（use_moe=False，暂跳过） |
| `MiniMindBlock` | Decoder Block | Pre-Norm + 残差连接的组装方式 | ✅ |
| `MiniMindModel` | 主干网络 | embedding → 多层 block → 输出 | ✅ |
| `MiniMindForCausalLM.generate` | 自回归解码 | 逐 token 生成的完整循环 | ✅ |

**架构要点（minimind-3 Dense）**：

- Decoder-Only，对齐 Qwen3 生态
- Pre-Norm + RMSNorm，SwiGLU 激活，RoPE + YaRN 外推
- q_heads=8、kv_heads=4（GQA），max_position_embeddings=32768，rope_theta=1e6
- d_model=768、n_layers=8，约 64M 参数

**检验标准**：能不看代码画出从 `input_ids` 到 `logits` 的完整数据流。 ✅

> 完成记录：已精读 `MiniMindConfig` → `RMSNorm` → RoPE → GQA → `Attention` → `FeedForward` → `MiniMindBlock` → `MiniMindModel` → `MiniMindForCausalLM.generate` 全链路，并通过对应面试题自测（`MoE` 部分 use_moe=False 按可选跳过）。已能画出从 `input_ids` 到 `logits` 的完整数据流。

---

## 阶段 2：Tokenizer（1 天）✅ 已完成

> 保姆级笔记见 [`Stage2.md`](./Stage2.md)，含 BPE 原理、vocab 拆解（256 + 6108 + 36 = 6400）、special tokens 作用、train_tokenizer.py 逐段解读，及动手练习。

**文件**：`trainer/train_tokenizer.py`、`model/tokenizer.json`、`model/tokenizer_config.json`

- 搞懂 BPE 原理、vocab size（6400）的含义、`<|endoftext|>` 等 special tokens 的作用。
- 动手：用 tokenizer 编码一段中文，观察它如何被拆成 token id。

**检验标准**：能解释「为什么同一个词在不同上下文下可能被切成不同的 token」。 ✅

> 完成记录：已搞懂 Byte-Level BPE 原理（词表 = 256 字节基表 + 6108 条合并 + 36 特殊 token），并实测验证「同一个『学』字在不同上下文切成不同 token」（学=490、学习=768、学生=2278、上学=[562,490]）。动手练习已写入 `myfile/Bpetokenizer.py`：词序对比、`苹果公司`切分、`skip_special_tokens` 对比、`apply_chat_template` 展开并定位 id 1/id 2 的位置。

---

## 阶段 3：预训练（2 天）⭐ 核心 ✅ 已完成

**文件**：`trainer/train_pretrain.py`、`dataset/lm_dataset.py`

- 理解：预训练本质是**无监督 next-token prediction**，loss 为交叉熵。
- 搞懂 `lm_dataset.py` 如何把语料切成固定长度样本、如何构造 `labels`（右移一位做 teacher forcing）。
- 重点看训练循环：混合精度、梯度累积、学习率 warmup、checkpoint 保存。

**动手**：小规模跑几步，观察 loss 下降趋势。

**检验标准**：能解释「预训练阶段模型到底在学什么」，以及 labels 与 input 的 shift 关系。 ✅

> 完成记录：待补充。

---

## 阶段 4：推理与解码（1 天）✅ 已完成

**文件**：`model/model_minimind.py` 的 `generate` 方法、`scripts/serve_openai_api.py`

- 搞懂 temperature / top-p / top-k / repetition_penalty 各自作用。
- 理解 KV Cache 为什么能让逐 token 生成变快。

**动手**：固定 prompt，分别改 temperature、top_p、top_k，观察输出的确定性/多样性变化。

**检验标准**：能说出「贪心解码 vs 采样解码」的差异，以及 KV Cache 的加速原理。 ✅

> 完成记录：已做动手实验 `myfile/verify_decode.py`，验证贪心 vs 采样。结论：贪心（do_sample=False，argmax）两次输出完全相同；采样（do_sample=True，按 softmax 概率抽）两次不同；temperature→0 分布变尖近似贪心、越大越随机；top_p=1.0 不做 nucleus 截断；top_k=n 只留前 n。另发现两点：`eval_llm.py` 写死 do_sample=True，故 `temperature=0.0` 会报错、且无 `--top_k` 参数（需直接调 generate）。

---

## 阶段 5：SFT（监督微调）（1–2 天）✅ 已完成

**文件**：`trainer/train_full_sft.py`

- 搞懂预训练与 SFT 的本质区别：
  - **格式**：prompt → answer 的对话结构（chat template）
  - **loss 只计算 answer 部分**，prompt 部分不参与
- 理解 chat template（如 `<|im_start|>` 等）如何把多轮对话转成训练样本。

**检验标准**：能解释「为什么预训练模型不能直接对话，需要 SFT 才能对齐指令」。

---

## 阶段 6：LoRA 与知识蒸馏（1–2 天）✅ 已完成

**文件**：`trainer/train_full_sft.py`

**文件**：`model/model_lora.py`、`trainer/train_lora.py`、`trainer/train_distillation.py`

- **LoRA**：低秩分解原理，只训练少量额外参数、冻结主模型。
- **知识蒸馏**：教师模型（大）指导学生模型输出分布（KL 散度）。

**检验标准**：能解释 LoRA 的 `W = W0 + BA` 分解，以及蒸馏 loss 的构成。

---

## 阶段 7：强化学习对齐（3–5 天）进阶可选✅ 已完成

**公共模块**：`trainer/rollout_engine.py`、`trainer/trainer_utils.py`（先读这两个）

**建议顺序**（由易到难）：

| 脚本 | 方法 | 核心思想 |
|---|---|---|
| `trainer/train_dpo.py` | DPO | 直接优化偏好对，无需显式 reward model |
| `trainer/train_ppo.py` | PPO | 经典 RLHF，含 critic / reward model |
| `trainer/train_grpo.py` | GRPO | 省 critic，组内相对奖励（DeepSeek-R1 所用） |
| `trainer/train_agent.py` | Agentic RL | 工具调用 + 自适应思考 |

**检验标准**：能画出 DPO、PPO、GRPO 各自的优化目标差异，并说出「为什么 GRPO 能省掉 critic」。

---

## 学习建议

1. **抓住主线（阶段 1 和 3）**：这是 LLM 区别于你已有知识的地方，其余阶段都在这两个地基上叠加。
2. **善用 README 的「模型」与「实验」章节**：里面的架构取舍讨论（如「深而窄 vs 宽而浅」的 Scaling 讨论）帮你理解「为什么这样设计」，而不只是「代码长什么样」。
3. **动手原则**：每阶段读完代码后，改一个超参（如 `n_layers`、`top_p`）观察变化，比纯读更有效。
4. **顺序别跳**：阶段 7 的 RL 依赖前面全部阶段，没有预训练 + SFT 基础直接看 PPO 会很吃力。

---

## 推荐学习节奏

| 时间 | 阶段 | 累计天数 |
|---|---|---|
| 第 1 周 | 阶段 0–3（推理 + 模型结构 + Tokenizer + 预训练） | 6–7 天 |
| 第 2 周 | 阶段 4–6（解码 + SFT + LoRA/蒸馏） | 3–5 天 |
| 第 3 周起 | 阶段 7（强化学习对齐，可选） | 3–5 天 |

---

> 2026-10-27 进展：阶段 0–7 已完成学习，下一轮转向 **AI Infra 实验巩固**，随后继续 nano-vllm。阅读完成与独立实验通过分开记录。

> 2026-10-28 实验进展：Lab01 核心练习有指导完成，已通过 loss/mask 函数验收并观察梯度、SFT 标签和截断边界。后续复写与反例进展见 [Lab01 练习记录](../records/Lab01_2026-10-28.md)。

> 2026-10-30 路线调整：后续复测只保留 AI Infra 核心，省略非关键实验和同类重复题。Lab00 已摸底，Lab01 核心收尾；接下来 Lab02 → Lab03 → Lab04 → Lab07。Lab05、Lab06 按项目需要选做，Lab08 当前省略。保留必要的正确性与性能验证，提示后完成和独立完成分开记录。

> 2026-10-30 实验进展：Lab02 最小因果 Attention 已在提示修正后通过数值一致性和未来信息隔离两项检查（2/2），GQA/RoPE 要点已讲解，详见 [Lab02 记录](../records/Lab02_2026-10-30.md)。当前启动 Lab03：直接运行 CPU 缓存一致性探针，学习者结果待提交，详见 [Lab03 记录](../records/Lab03_2026-10-30.md)。

> 2026-11-02 实验进展：Lab03 的 CPU/manual 探针由学习者运行并通过，四种分块方式与整段前向在容差内一致，最大绝对误差约 `2.38e-7`，最终缓存均为 13,312 字节；未来信息隔离检查通过。容量函数已实现并提交 1/1 通过结果，缓存位置与分块可见范围完成讲解，详见 [Lab03 记录](../records/Lab03_2026-10-30.md)。当前进入 [Lab04 性能测量](../records/Lab04_2026-11-02.md)，先跑一组 CPU cache on/off 对照，学习者结果待提交。

> 2026-11-02 Lab04 结果：学习者运行 CPU 单线程、float32、batch=1、prompt=128、32 个预测步骤的 cache on/off 对照，各预热 3 次并测量 7 次。已核对报告及原始值，开启缓存后后续 forward 平均耗时的中位数从 1.7546 ms 降至 0.7445 ms，总耗时中位数从 56.2215 ms 降至 24.5992 ms（约 2.29 倍加速）；prefill 中位数接近。当前核心测量收尾，下一步 Lab07 个人改造，详见 [Lab04 记录](../records/Lab04_2026-11-02.md)。本次为既有工具的运行分析，尚未实施个人缓存改造。

> 2026-11-02 GPU 补充：应学习者请求，助手配置复用 CUDA PyTorch 的实验 venv，GPU 正确性检查通过；同环境 CPU/GPU 对照显示，本次微型模型在 GPU 上开启缓存的收益很小，CPU 开启缓存更快。版本、原始报告和隐式同步等开销分析见 [GPU 补充记录](../records/Lab04_GPU_2026-11-02.md)。

> 2026-11-02 深度实验：应学习者建议，助手扩展层数参数并完成固定 hidden=64 的 2/4/8/16 层 CPU/GPU、缓存开关对照，8 组正确性检查全部通过。当前规模下 GPU 缓存路径仍未反超 CPU；缓存容量与层数成正比。数据含 2 层 CPU 的明显波动，详见 [深度对照报告](../records/Lab04_depth_sweep_2026-11-02.md)。作为项目中的性能分析子实验，后续继续个人复现和有证据的单项改造。

> 2026-11-02 宽度与 batch 实验：固定 8 层，助手按学习者要求完成 H64/256/768、B1 的宽度组，以及 H256、B1/4/16 的 batch 组。10 组配置/设备正确性检查全部通过，保留 140 次计时。开启缓存时，H768/B1 的 GPU 总耗时约 283 ms、CPU 单线程约 459 ms；H256/B16 的 GPU 约 292 ms、CPU 约 849 ms。报告区分总时间、后续 forward 和吞吐，不将设备或 batch 差异写成个人软件优化，详见 [规模对照报告](../records/Lab04_scale_sweep_2026-11-02.md)。

> 2026-11-02 时间线补充：助手按学习者追问使用 Nsight Systems，为 L8/H64/B1、cache on 实测 3 次 trace，另测 7 次普通基线。主线程启动 API 约占采集窗口 33.57%，API 之外约 65.98%，同步 API 约 0.12%；另一条 GPU 时间线中 kernel 覆盖约 3.54%，包含计算与内部访存。采集有明显扰动，不能将这些比例直接套用到未采集运行，详见 [时间占比报告](../records/Lab04_profile_2026-11-02.md)；完整面试复盘已追加相应证据。

> 2026-11-03 路线推进：按学习者要求，Lab04 性能实验收尾。当前进入 Lab07 预分配 KV Cache 的代码实现，第一步只补单层 K/V 空间分配、理解容量与有效长度；待学习者提交，详见 [Lab07 记录](../records/Lab07_2026-11-03.md)。完成核心改造与正确性验证后衔接 nano-vllm。

配套入口：

- [推理性能实验复盘与面试讲述](../records/Inference_Performance_Retrospective_2026-11-02.md)：保存从 GPU 小模型反例到深度、宽度及 batch 对照的完整思路，附结果、局限和简历使用口径。

- [AI Infra 巩固实验](../LAB_GUIDE.md)：当前重点为 Attention、KV Cache、性能测量和一个个人工程改动。
- [36 道面试题与闭卷自测](../INTERVIEW_PRACTICE.md)：按当前核心主题选题，不要求逐题刷完。
- [个人项目与简历准备](../PORTFOLIO_PLAN.md)：缓存改造、正确性与性能证据，以及与 nano-vllm 的衔接。
- [可运行的实验工具](../labs/README.md)：数学函数填空、自动验收和真实模型探针。
- [实验记录模板](../LAB_RECORD_TEMPLATE.md) 与 [交付验证范围](../VERIFICATION.md)。
