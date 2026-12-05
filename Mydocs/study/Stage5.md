# 阶段 5：SFT（监督微调，保姆级笔记）

> 文件：`trainer/train_full_sft.py`、`dataset/lm_dataset.py`（`SFTDataset`）
> 目标：搞懂预训练与 SFT 的本质区别（格式 + loss 只算 answer）；理解 chat template 如何把多轮对话转成训练样本。
> 前置：阶段 2 的 chat template / special tokens、阶段 3 的 labels 与 loss。

---

## 0. 先建立「整体画面」

预训练让模型学会了「续写任何文本」，但你问它「1+1 等于几」，它不会乖乖回答「2」，而是续写一段像「1+1=2 请听下回分解……」的散文——因为它只知道「预测下一个词」，不知道「对话」这个游戏规则。

SFT 要做的，是用**带标注的 QA 对话数据**（prompt→answer），把模型从「续写器」校准成「问答助手」：

```
预训练模型（会续写，不会答题）
   │  SFT：喂「问题→标准答案」的对话对
   │  只对「答案部分」算 loss（prompt 部分标 -100 忽略）
   ▼
SFT 模型（看到问题，补出答案）
```

一句话定位：**预训练学的是「语言」，SFT 学的是「格式与指令」——用对话样本教会模型：看到 `<|im_start|>user` 就该等 answer。**



---

## 1. 预训练 vs SFT：三处本质区别

| 维度 | 预训练（阶段 3） | SFT（本阶段） |
|---|---|---|
| 数据形态 | 纯文本段落 | 结构化对话 `[{role, content}]` |
| 样本构造 | `[BOS] 文本 [EOS]` 截断 padding | `apply_chat_template` 展开成带特殊 token 的文本 |
| labels | 全序列参与（仅 pad 处 -100） | **只有 assistant 的 answer 部分参与**，其余 -100 |
| 学习目标 | 预测任意下一个词 | 预测「高质量回答」 |
| 学习率 | 5e-4（大步） | 1e-5（小步，防止遗忘已学语言） |

最核心的区别就是第 3 行——**loss 只算 answer**，这是 SFT 的灵魂。

构造`questrion`和 `answer`，但是只算`answer` 做 loss

---

## 2. SFTDataset：对话数据怎么变成样本

`dataset/lm_dataset.py` 的 `SFTDataset`。分两步：先拼 prompt，再生成 labels。

### 2.1 create_chat_prompt：拼 prompt

原始数据`message`是按轮次存放的：

```python
[
    {"role": "user", "content": "你好"},
    {"role": "assistant", "content": "你好！"}
]
```

`apply_chat_template(..., tokenize=False)` 会按 tokenizer 中的聊天模板，把角色、内容和消息边界串起来。

```python
def create_chat_prompt(self, conversations):
    messages = [...转化 tools/tool_calls...]
    return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, tools=tools)
```

展开成：

```
<|im_start|>user
你好<|im_end|>
<|im_start|>assistant	
你好！<|im_end|>
```

注意 `add_generation_prompt=False`（训练时**不需要**在末尾额外加 assistant 头，因为答案是已知的、已经写进样本里了）。

### 2.2 generate_labels：只让 answer 参与 loss（本阶段最核心）

```python
def generate_labels(self, input_ids):
    labels = [-100] * len(input_ids)          # ① 全部先标成 -100（全忽略）
    i = 0
    while i < len(input_ids):
        if input_ids[i:i+len(self.bos_id)] == self.bos_id:   # ② 找到每个 <|im_start|>assistant
            start = i + len(self.bos_id)      #           （bos_id = "<|im_start|>assistant\n"）
            end = start
            while input_ids[end:end+len(self.eos_id)] != self.eos_id:  # ③ 找到对应的 <|im_end|>
                end += 1
            for j in range(start, min(end + len(self.eos_id), self.max_length)):
                labels[j] = input_ids[j]      # ④ 这段 assistant 的 contents 设为真实 label
            i = end + len(self.eos_id)
        else:
            i += 1
    return labels
```

逻辑拆解：
- 初始化全 `-100`（默认所有位置都不参与 loss）。
- `self.bos_id` 是 `<|im_start|>assistant\n` 的 token id——**它是「答案开始」的标记**。
- 每扫到一个 `<|im_start|>assistant`，就把它后面的 `<|im_end|>` 之前（含 eos）的整段，映射成真实 label。
- 结果：**只有 assistant 的回答部分 label 是真实 token，prompt（含 system/user 内容）全是 -100**。

### 2.3 为什么 loss 只算 answer？

如果 prompt 也参与 loss，模型会被逼着「重新预测 question 本身」——这是浪费且有害的：它会让模型倾向于「复述问题」而不是「回答问题」。只对 answer 算 loss，梯度就只引导模型**学会在给定 prompt 后产出高质量 answer**，这恰恰是对话的目标。

形式上再看一眼 `model_minimind.py` 的 forward：

```python
loss = F.cross_entropy(logits[:-1].view(-1, V), labels[1:].view(-1), ignore_index=-100)
```

prompt 位置的 label 是 -100，`cross_entropy` 直接忽略——和阶段 3 的 pad 忽略是同一个机制，只是这里 -100 的语义升级为「非目标区域」。

---

## 3. train_full_sft.py 与预训练脚本的异同

训练循环骨架和阶段 3 **几乎一模一样**（init → AdamW → AMP → 梯度累积 → 保存），这是作者刻意保持的一致性。差异只在三处：

```python
# ① 数据集换成 SFTDataset
train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)

# ② 基于预训练权重，而不是 from_weight='none'
parser.add_argument('--from_weight', default='pretrain')   # 从预训练权重接着训

# ③ 学习率小一个数量级
parser.add_argument("--learning_rate", default=1e-5)        # 预训练是 5e-4
```

第 ② 点最关键：SFT **不会从头训**，而是加载阶段 3 训好的 `pretrain_768.pth`（`init_model` 里 `from_weight` 非 'none' 时 `torch.load` 权重），在之上微调。第 ③ 点用小学习率是为防止「灾难性遗忘」——模型已经花大成本学会了语言，SFT 只需微调对齐，步子大了会把语言能力冲垮。

---

## 4. 动手：理解一局对话的 labels 长什么样

可以用一个最小脚本，直接观察 `generate_labels` 的效果（不实际训练）：

```python
from transformers import AutoTokenizer
from dataset.lm_dataset import SFTDataset
# 或手动：对一段 apply_chat_template 结果，打印每个位置的 id、decode、是否参与 loss
```

更直观的做法（思路）：把一段对话 `[{user:"你好"},{assistant:"你好！"}]` 展开后，逐位置打印：

```
pos  id   decode          参与loss?
0    1    <|im_start|>    ✗ (-100)
1    ..   user            ✗
2    234  \n              ✗
3    ..   你好            ✗
4    2    <|im_end|>      ✗
5    234  \n              ✗
6    1    <|im_start|>    ✗
7    ..   assistant       ✗
8    ..   \n              ✗
9    ..   你好！          ✓  ← 从这里开始是真实 label
10   2    <|im_end|>      ✓
```

可以看到 loss 只在 `assistant` 的内容段生效。

---

## 5. 检验标准与面试自测

**检验标准**：能解释「为什么预训练模型不能直接对话，需要 SFT 才能对齐指令」。

答案：预训练模型用来预测下一个词，SFT用来训练模型得到高质量的回答，学习规则

**自测题**：

1. 预训练模型为什么不会「回答问题」而只会「续写」？ → 它只学过 next-token prediction，没学过「对话格式」和「问题→答案」的对应。

2. SFT 数据长什么样？和预训练数据的本质区别？

    → 结构化 `[{role, content}]` 对话 vs 纯文本段落；SFT 有**明确的 prompt→answer 标注**。

3. `generate_labels` 里 -100 代表了什么？为什么 prompt 部分要标 -100？ → -100 表示该位置不参与 loss；只让 answer 参与，**避免模型学习复述问题**。

4. SFT 的学习率为什么比预训练小很多？ → 微调对齐而非重新学语言，大 lr 会导致灾难性遗忘。

5. SFT 是基于哪个权重训练的？为什么不能从头训？ → 基于预训练权重；从头训**没有语言基础**，也无法直接学会对话。

---

> 阶段 5 通关。下一阶段（阶段 6 LoRA / 蒸馏）是两种「更省资源的微调/压缩」手段：LoRA 冻结大模型只训少量低秩参数，蒸馏让小模型「抄」大模型的答案分布。