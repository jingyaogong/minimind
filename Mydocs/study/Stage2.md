# 阶段 2：Tokenizer（保姆级笔记）

> 文件：`trainer/train_tokenizer.py`、`model/tokenizer.json`、`model/tokenizer_config.json`
> 目标：搞懂 BPE 原理、vocab size（6400）的含义、special tokens 的作用；动手编码一段中文，理解「为什么同一个词在不同上下文下可能被切成不同 token」。
> 上一个阶段我们关心的是「token id 进入模型后怎么流转」，这个阶段补上前置一环：「**文字是怎么变成 token id 的**」。

---

## 0. 先建立「整体画面」（读代码前必看）

在阶段 1 里，模型的输入是 `input_ids`（一堆整数 id），输出是 `logits`。但你一定有个悬而未决的问题：**「你」「爱」「代码」这些汉字，是怎么变成 `[101, 802, 305]` 这种数字的？**

答案就是 Tokenizer（分词器）。它是模型和人类文字之间唯一的「翻译官」：

```web-idl
人类文字 "我来自月球"
     │  tokenizer.encode()   （文字 → 数字，编码）
     ▼
  [463, 4666, 1728, 1143]     ← 交给模型
     │
     │  （模型算出 logits，采样出新的 id  6123）
     ▼
  tokenizer.decode()           （数字 → 文字，解码）
 "的回答是…"
```

一句话定位：**Tokenizer 是把「人类可读的字符串」和「模型能计算的整数张量」互相转换的模块**。它必须满足两个硬条件：

1. **无损可逆**：任意一段文字 encode 再 decode，要能原样还原（`decoder一致性 == True`）。
2. **词表有限**：文字无限多，但模型最后的 `lm_head` 只能输出 `vocab_size` 个分数（MiniMind 是 6400），所以 tokenizer 必须把无限文字映射到有限的 6400 个 id 里。

这就是所有复杂性的来源：**用有限的 6400 个「词条」，表达无限的中英文文本**。

---

## 1. vocab_size = 6400 到底装了什么？

这是阶段 2 最重要的一张拆解表。`len(tokenizer) = 6400`，但它不是 6400 个「汉字字典」，而是三部分的叠加：

| 组成 | 数量 | 内容 | 说明 |
|---|---|---|---|
| **字节基表（base alphabet）** | 256 | `\x00` ~ `\xFF` 每一个字节 | Byte-Level BPE 的地基，任何文字都能用字节表示 |
| **BPE 合并规则（merges）** | 6108 | 从字节逐步合并出的「常见片段」 | 高频相邻对合并，见 §2 |
| **特殊 token（added_tokens）** | 36 | `<|endoftext|>` 等 | id 0~35，被固定占位，见 §3 |
| **合计** | **6400** | | 256 + 6108 + 36 = 6400 ✓ |

关键认知：**MiniMind 的词表不是「字库」，而是「字节 + 合并规则」**。它没有显式存一个「所有汉字表」，而是通过 BPE 把高频的文字片段（无论是英文词根 `app`、还是中文词 `学习`）合并进词表。

让我读代码验证一下这个拆解（`model/tokenizer.json` 的 `model` 字段）：

```web-idl
model.type            : "BPE"
model.vocab           : 6400 条（所有可编码的 token 及各自 id）
model.merges          : 6108 条（合并规则列表）
model.pre_tokenizer   : "ByteLevel"   ← 关键：在「字节」层面工作
added_tokens          : 36 条（特殊 token）
```

`merges` 列表长这样（每行一条「把 A 和 B 合并成 AB」的规则）：

```python
merges[:5]  = [['ï','¼'], ['ä','¸'], ['ï¼','Į'], ['ç','ļ'], ['çļ','Ħ']]
```

里面那堆 `ï ¼ ä ¸` 看起来是乱码，其实它们是**字节**（Byte-Level）。汉字在 UTF-8 里要占 3 个字节，所以在 BPE 眼里「深度学习」不是 4 个字符，而是一串 12 个字节，合并规则就作用在这串字节上。

---

## 2. BPE（Byte-Pair Encoding）原理

BPE 是「字节对编码」，名字很吓人，思想极简单，就一句话：**反复找「训练语料里出现频率最高的相邻字节对」，把它合并成一个新符号，直到词表装满。**

### 2.1 为什么要从「字节」开始？

传统「按词切分」会遇到致命问题：英文有几十万词，中文能组合出无穷多的词，「苹果公司」和「一个大苹果」里的「苹果」要分两个还是三个词？没有规律的词表会爆掉。

Byte-Level BPE 的思路是**自底向上**：

1. 先承认最原子的单位是 **256 个字节**（这是任何 UTF-8 文本的公共底座，中文英文宇宙文都能拆成字节）。
2. 然后观察数据：「`å` 和 `º`（构成「学」字的 UTF-8 字节片段）总是一起出现」，那就合并它们。
3. 合并后的新片段频率又很高时，继续和别的片段合并……如此迭代。

这样「苹果」高频 → 合并成 `苹果`；「苹果公司」也高频 → 可能进一步合并成 `苹果公司`。**词表里装的都是「数据里真实高频出现的片段」**，不会浪费位置给冷门组合。

### 2.2 训练过程（对 `train_tokenizer.py` 的 BpeTrainer 本质）

```web-idl
第 0 步：词表 = 256 个字节，全语料被拆成一串字节
第 1 步：统计所有相邻字节对的出现次数
第 2 步：取出现次数最多的那一对，合并成一个新 token 加入词表
第 3 步：全语料里这对字节被替换成新 token
…… 重复 2、3，直到词表 size 达到 vocab_size - 特殊token数
```

MiniMind 设 `vocab_size=6400`，预留 36 个特殊 token，所以 BPE 可以合并 6400−256−36 = **6108 次**。这正好对上 `merges` 列表的长度 6108。

### 2.3 编码时（encode）是怎么用这套规则的？

训练得到的是**一套有优先级的合并规则**（先合并的优先级高）。编码一段文字时：

1. 先把文字拆成 256 字节串；
2. **从左到右扫**，每次找到「当前相邻字节对里，合并优先级最高的那对」把它合并；
3. 没有可合并的对了，剩下的每个片段就是一个 token，查表得到 id。

注意：这个过程是**确定的（deterministic）**——同一段文字、同一份规则，永远编码出同样的结果。所以不是「随机切」，而是「**按训练时学到的频率优先级，贪心地切**」。

### 2.4 经典案例：`apple` 为什么被切成 `app` + `le`

实测（`minimind-3` 官方 tokenizer）：

```web-idl
text   : apple
ids    : [2775, 361]      → tokens: 'app' | 'le'

text   : apples
ids    : [2775, 1907]     → tokens: 'app' | 'les'

text   : app
ids    : [2775]           → tokens: 'app'（单独成词）
```

解读：训练语料里 `app`、`le`、`les` 都是高频片段（app 来自 app/store/apply…，les 来自复数后缀），所以：
- `apple` = `app` + `le`（两个高频片段拼起来，比单独一个 `apple` 更省词表）；
- `apples` = `app` + `les`（`les` 这个常见词尾也进了词表）。

这体现了 BPE 的核心哲学：**用「常见前缀 + 常见后缀」的组合来覆盖海量未见过的词，而不是为每个完整单词单独留位置。**

---

## 3. Special Tokens 的作用

这 36 个特殊 token（`added_tokens`，占 id 0~35）是模型训练和对话的「格式标记语言」。MiniMind 对齐 Qwen3 生态，主要用这三个打头阵：

| id | token | 角色 | 作用 |
|---|---|---|---|
| 0 | `<\|endoftext\|>` | pad / unk | 充当填充位，也当「未知词」兜底 |
| 1 | `<\|im_start\|>` | BOS | 标志一条消息开始（im = intent message） |
| 2 | `<\|im_end\|>` | EOS | 标志一条消息结束，**生成时见到它就停** |
| 3~20 | `<\|object_ref_start\|>`、`<\|vision_\*\|>`、`<\|audio_\*\|>`、`<tts_\*>` … | 多模态占位 | vision/audio/video/tts 等扩展用的 structure token |
| 21~26 | `<tool_call>`、`<tool_response>`、` thinking`、` response` | 工具/思考 | agent 工具调用、推理思考标记 |
| 27~35 | `<\|bufferN\|>` | 预留缓冲 | 空占位，为未来扩展预留 id |

### 3.1 最重要的一行：eos_token 让生成「知道何时停」

在 `eval_llm.py` 里有一行：

```python
generated_ids = model.generate(..., eos_token_id=tokenizer.eos_token_id)
```

`eos_token_id = 2`（`<|im_end|>`）。模型生成是「一个 token 一个 token 吐」，如果永远停不下来就会一直胡说八道。**当模型吐出了 `<|im_end|>` 这个 id，就表示「这句话我说完了」，生成逻辑立即终止。** 这就是 special token 最硬核的实用价值。

### 3.2 chat template：把多轮对话串成一段文本

看一段实测（`apply_chat_template` 输出）：

```web-idl
<|im_start|>user
你来自哪里？<|im_end|>
<|im_start|>assistant
 thinking

 response

```

解读：
- `<|im_start|>user` 表示「下面开始是用户说的话」；
- `<|im_end|>` 表示「这条消息结束」；
- ` thinking` / ` response`（注意带一个前导空格）是 MiniMind 的「推理思考 / 正式回答」两段式标记。

**为什么 SFT 阶段（阶段 5）的 loss 只算 answer 部分？** 就是因为这些特殊 token 把文本清楚地分成了「prompt 区」和「answer 区」，训练时靠它们做位置定位。阶段 2 只需记住：**chat template 负责把 `[{role, content}, ...]` 这种结构化对话，语义无损地压平成一段 token 序列**。

对应 id 编码：

```
'<|im_start|>user\n你来自哪里？<|im_end|>...'  →
ids: [1, 832, 311, 234, 441, 4666, 1742, 852, 776, 2, ...]
 ↑  <|im_start|> = 1                       ↑ <|im_end|> = 2
```

### 3.3 为什么 `<|im_start|>` 这些符号要用反人类的长名字？

因为普通文本里几乎不可能出现 `|` 和 `<` 连成一串的字符串，**用这种独特符号能保证它不会和真实内容冲突**、不会被 BPE 意外拆开。代码里把它们显式加入 special tokens 并固定 id（`token_id 1 永远是 im_start`），这样模型和 tokenizer 双方都对「1 号 = 开始说话」达成共识。

---

## 4. train_tokenizer.py 逐段解读

> 注释开头就声明「不建议再训练，仅供学习」，因为**换一套词表训练出的模型，输出格式完全不兼容**，会割裂社区复现。所以我们只读不重训，重点看「它做了什么」。

### 4.1 数据来源

```python
DATA_PATH = '../dataset/sft_t2t_mini.jsonl'   # 用 SFT 对话语料训练
VOCAB_SIZE = 6400
SPECIAL_TOKENS_NUM = 36

def get_texts(data_path):
    for line in f:                          # 逐行读 jsonl
        data = json.loads(line)
        contents = [item['content'] for item in data['conversations']]
        yield "\n".join(contents)           # 把每轮对话的 content 抽出来喂给 BPE
```

要点：**BPE 是在真实语料上「数频率」学出来的**，语料越贴近使用场景，合并出来的片段越有用（所以用对话语料而不是随便一本书）。

### 4.2 组装 tokenizer 的四个零件

```python
tokenizer = Tokenizer(models.BPE())                                   # ① 核心模型：BPE
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)  # ② 预分词：字节级
tokenizer.decoder = decoders.ByteLevel()                              # ③ 解码器：字节级还原
trainer = trainers.BpeTrainer(vocab_size=6400, special_tokens=all_special_tokens)  # ④ 训练器
```

四个概念要分清：

| 零件 | 英文 | 一句话职责 |
|---|---|---|
| model | BPE | 保存 vocab + merges，负责「字节串 → id」的实际转换 |
| pre_tokenizer | ByteLevel | 编码前把字符串转成字节序列；`add_prefix_space=False` 表示词首不加空格 |
| decoder | ByteLevel | 解码后把字节序列还原成字符串 |
| trainer | BpeTrainer | 执行 §2.2 的「统计→合并」循环 |

### 4.3 特殊 token 清单怎么构造

```python
special_tokens_list = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", ...]   # 21 个真正的 special
additional_tokens_list = ["<tool_call>", ..., " thinking", " response"]      # 6 个附加 token
num_buffer = 36 - len(special_tokens_list + additional_tokens_list)          # 36 - 27 = 9
buffer_tokens = [f"<|buffer{i}|>" for i in range(1, 10)]                     # 9 个 buffer 占位
all_special_tokens = special_tokens_list + additional_tokens_list + buffer_tokens  # 共 36
```

`special_tokens_list`（21 个）是「真 special」（`"special": True`），`additional_tokens_list` + `buffer_tokens` 是「假 special」（`"special": False`）。区别在 HF 生态里：**special token 加 `add_special_tokens` 时会自动注入**（比如 pair 编码自动加 im_start/im_end），且解码默认可见。

### 4.4 评估函数里的两个硬指标

```python
print('tokenizer词表长度：', len(tokenizer))            # 应为 6400
response = tokenizer.decode(input_ids) 
print('decoder一致性：', response == new_prompt)        # 应为 True（无损可逆）
print('压缩率测试（Chars/Tokens）：')                     # 平均每个 token 装几个字符
```

- **词表长度** = 6400，验证 §1 的拆解；
- **decoder 一致性** = True，验证「文字 → id → 文字」无损往返；
- **压缩率**：中文约 1~2 字符/token，英文约 4 字符/token（见 §5.3）。压缩率越高，同样的 token 预算能装下的文本越长。

---

## 5. 动手：用 tokenizer 编码中文

运行这段（`minimind-3` 官方 tokenizer，conda 环境 `minimind`）：

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('./minimind-3')

def show(text):
    ids = tok.encode(text)
    parts = [tok.decode([i]) for i in ids]   # 每个 id 单独解码，看切分边界
    print(text, '->', ids)
    print(' 切分:', ' | '.join(parts))
```

### 5.1 中文是怎么被切的

实测结果：

```
深度学习        -> [3508]                    切分: 深度学习      （整个词一个 token）
深度            -> [2663]                    切分: 深度
学习            -> [768]                     切分: 学习
人工智能        -> [2225]                    切分: 人工智能
中华人民共和国  -> [388, 2750, 4408, 1173, 334, 763]
                                            切分: 中 | 华 | 人民 | 共 | 和 | 国
我来自月球      -> [463, 4666, 1728, 1143]   切分: 我 | 来自 | 月 | 球
```

能观察到的规律：

1. **高频词整体成 token**：`深度学习`、`人工智能` 这些语料里频繁出现的词，被 BPE 合并成了**单个 id**（一个 token 装 4 个字，压缩率极高）。
2. **低频/生僻组合按字切**：`中华人民共和国` 里的「人民」是高频词整体保留，但「中华」「共和」「国」各自独立——因为「中华」的合并优先级没有高到把整串吞掉。
3. **这是字节级操作**：汉字在 UTF-8 里是 3 字节，但 `decode([id])` 能正确还原成汉字，正是 ByteLevel decoder 的功劳。

### 5.2 同一个「学」字在不同上下文切成不同 token（检验标准核心）

这就是本阶段检验标准的正解，实测：

```
学    -> [490]          单独一个「学」是一个 token
学习  -> [768]          「学习」合并成了一个 token（不是 ？+学）
学生  -> [2278]         「学生」合并成了一个 token
学校  -> [4664]         「学校」合并成了一个 token
上学  -> [562, 490]     「上」+「学」两个 token（没合并！）
大学  -> [5143]         「大学」合并成了一个 token
数学  -> [2977]         合并
化学  -> [4197]         合并
```

**同一个「学」字，出现了 490（单独）、768 的一部分、2278 的一部分、4664 的一部分、5143 的一部分…完全不同的 id。** 为什么？

答案回到 §2.2 的机制：**BPE 合并是按「语料频率」贪心固定的**。

- 「学习」「学生」「学校」「大学」「数学」这些**二字组合在语料里出现频率足够高**，所以训练时它们被各自「撮合」成了独立 token——于是「学」字一旦跟「习/生/校/大/数」相邻，就被整体吞进那个高频 token 里，id 是「整个词」的 id（768、2278…），不再是「学」自己的 id 490。
- 而「上学」这种组合**频率不够高**，没达到被合并的门槛，所以「上」和「学」只能各自单独编码，此时的「学」才露出它自己的 id 490。

**一句话结论**：BPE 的切分不是「按字典查字」，而是「按训练时学到的合并优先级，贪心地识别高频片段」。**同一个字/子串，落在高频组合里就被当成大 token 的一部分，落不进高频组合就退回去单独成 token**——这就是「为什么同一个词在不同上下文下可能被切成不同 token」。

### 5.3 动手练习清单（建议自己跑一遍）

用 `tok.encode('猫追狗')` 观察输出，和 `tok.encode('狗追猫')` 对比——coder 是否不同、id 是否不同。

```web-idl
==================== 练习 1：'猫追狗' vs '狗追猫' ====================
text : 猫追狗
  ids : [3583, 2369, 5369]
  cut : 猫 | 追 | 狗

text : 狗追猫
  ids : [5369, 2369, 3583]
  cut : 狗 | 追 | 猫
```

用 `tok.encode('苹果公司')`，看「苹果」「公司」「苹果公司」哪个是独立 token。

```
text : 苹果
  ids : [5504]
  cut : 苹果

text : 公司
  ids : [1429]
  cut : 公司

text : 苹果公司
  ids : [5504, 1429]
  cut : 苹果 | 公司
```

用 `tok.decode(some_ids, skip_special_tokens=False)` 和 `=True` 对比，理解 special token 在解码时是否被隐藏。

```web-idl
==================== 练习 3：special token 解码是否被隐藏 ====================
some_ids : [1, 832, 311, 234, 1968, 2]

skip_special_tokens=False -> '<|im_start|>user\n你好<|im_end|>'
skip_special_tokens=True  -> 'user\n你好'

---- 逐个 id 对照（标出 special/普通）----
  id     1 | special=True  | decode='<|im_start|>'
  id   832 | special=False | decode='us'
  id   311 | special=False | decode='er'
  id   234 | special=False | decode='\n'
  id  1968 | special=False | decode='你好'
  id     2 | special=True  | decode='<|im_end|>'
```

用 `tok.apply_chat_template([{'role':'user','content':'你好'}], tokenize=False, add_generation_prompt=True)` 观察 chat template 如何展开，找到 id 1 和 id 2 的位置。

```web-idl
==================== 练习 4：chat template 展开 ====================
prompt : '<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

ids    : [1, 832, 311, 234, 1968, 2, 234, 1, 1388, 570, 811, 234, 25, 234, 234, 26, 234, 234]    

---- id 1 / id 2 的位置 ----
  pos  0 : id=1  <|im_start|>
  pos  1 : id=832  'us'
  pos  2 : id=311  'er'
  pos  3 : id=234  '\n'
  pos  4 : id=1968  '你好'
  pos  5 : id=2  <|im_end|>
  pos  6 : id=234  '\n'
  pos  7 : id=1  <|im_start|>
  pos  8 : id=1388  'ass'
  pos  9 : id=570  'ist'
  pos 10 : id=811  'ant'
  pos 11 : id=234  '\n'
  pos 12 : id=25  '<think>'
  pos 13 : id=234  '\n'
  pos 14 : id=234  '\n'
  pos 15 : id=26  '</think>'
  pos 16 : id=234  '\n'
  pos 17 : id=234  '\n'
```

---

## 6. 检验标准与面试自测

**检验标准**：能解释「为什么同一个词在不同上下文下可能被切成不同的 token」。（答案见 §5.2）

**自测题**（闭卷回答后对照）：

1. MiniMind 的词表 6400 是怎么组成的？ → 256 字节基表 + 6108 条 BPE 合并 + 36 个特殊 token。
2. BPE 训练的每一步在做什么？为什么它天然支持「没见过的词」？ → 每次合并语料中最高频的相邻字节对；没见过的新词也能拆成字节再按已知合并规则拼出，不会出现「查不到」。
3. `<|im_start|>` 和 `<|im_end|>` 分别对应什么 id？推理时哪个决定「停止生成」？ → 1 和 2；`<|im_end|>`（=2）是 eos_token，生成见到即停。
4. ByteLevel 预分词器为什么能让一个 tokenizer 同时处理中英文甚至表情符号？ → 它在字节层面工作，任何 UTF-8 文本（含中文 3 字节、emoji 4 字节）都能拆成 256 字节的子集，共享同一套层表。
5. 为什么注释说「不建议重新训练 tokenizer」？ → 换词表会导致 token id 语义完全改变，训练出的模型输出与社区模型不兼容，破坏复用性。

---

> 阶段 2 通关。下一阶段（阶段 3 预训练）你将看到：这些 token id 如何被 `lm_dataset.py` 切成固定长度样本、`labels` 如何右移一位做 teacher forcing，以及交叉熵 loss 怎么算——tokenizer 在这里打好了「文字 → id」的地基。