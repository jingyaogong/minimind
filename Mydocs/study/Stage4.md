# 阶段 4：推理与解码（保姆级笔记）

> 文件：`model/model_minimind.py` 的 `generate` 方法、`scripts/serve_openai_api.py`
> 目标：搞懂 temperature / top-p / top-k / repetition_penalty 各自作用；理解 KV Cache 为什么让逐 token 生成变快。
> 前置：阶段 1 §9 已讲过 `generate` 的大框架，本阶段钻进「采样」和「缓存」两个细节。

---

## 0. 先建立「整体画面」

训练完的模型是一个「下一词预测器」。推理时我们手里只有 prompt，要让它一口气「续写」出一整段回答。`generate` 做的事就是**一个 token 一个 token 地循环**：

```web-idl
prompt → 模型前向 → logits（词表 6400 个分数）
                          │  ① 温度缩放 ② 重复惩罚 ③ top-k 过滤 ④ top-p 过滤
                          ▼
                    softmax → 概率分布
                          │  multinomial 采样（或 argmax 贪心）
                          ▼
                    选出 next_token → 拼回序列 → 用 KV Cache 加速下一轮
                          │
                    判断是否命中 eos 或到 max_new_tokens → 停
```

一句话定位：**采样策略决定「输出的随机性/多样性」，KV Cache 决定「生成的速度」。**

---

## 1. `generate` 方法逐段解读

完整代码在 `model/model_minimind.py:257`。按执行顺序拆：

### 1.1 主循环骨架

```python
@torch.inference_mode()            # 推理模式：不存梯度、不建计算图，省显存加速
def generate(self, inputs=None, ..., max_new_tokens=8192, temperature=0.85, top_p=0.85,
             top_k=50, eos_token_id=2, do_sample=True, repetition_penalty=1.0, ...):
    finished = torch.zeros(B, dtype=torch.bool)         # 每个 batch 样本是否已结束
    for _ in range(max_new_tokens):                     # 最多生成 max_new_tokens 个 token
        past_len = past_key_values[0][0].shape[1] if past_key_values else 0
        outputs = self.forward(input_ids[:, past_len:], ...)   # 只喂「新 token」
        logits = outputs.logits[:, -1, :] / temperature # 只取最后一个位置的 logits
        # ... 下面的惩罚/过滤/采样 ...
        next_token = torch.multinomial(...) if do_sample else torch.argmax(...)
        input_ids = torch.cat([input_ids, next_token], dim=-1)  # 拼回序列
        past_key_values = outputs.past_key_values if use_cache else None
        if eos_token_id is not None:
            finished |= next_token.squeeze(-1).eq(eos_token_id)  # 命中 eos 就打标记
            if finished.all(): break                             # 全结束就停
```

关键点：`@torch.inference_mode()` 比 `torch.no_grad()` 更彻底，连 autograd 追踪都关掉，适合纯推理。`input_ids[:, past_len:]` 配合 KV Cache——**有多长缓存就只算多出来的那 1 个 token**。

### 1.2 温度 temperature：控制「随机性的浓度」

```python
logits = outputs.logits[:, -1, :] / temperature
```

在 softmax 之前，把所有 logits 统一除以 `temperature`：

- `temperature → 0`：logits 被放大，softmax 后几乎变成 one-hot（退化成**贪心/确定**）。
- `temperature = 1`：不做任何缩放，输出「原始」分布。
- `temperature → ∞`：logits 被压扁，softmax 后趋近**均匀分布**（完全随机胡说）。

直觉：**温度越高，概率分布越「平」**（各候选差别被抹平 → 更随机多样）；**越低越「尖」**（最高分者一骑绝尘 → 更确定保守）。

### 1.3 repetition_penalty 重复惩罚：治「车轱辘话」

模型有时会陷入「复读机」——反复吐同一个词。惩罚机制：

```python
if repetition_penalty != 1.0:
    for i in range(input_ids.shape[0]):
        seen = torch.unique(input_ids[i])       # 已经出现过的所有 token
        score = logits[i, seen]
        # 正分数除以 penalty（降权），负分数乘以 penalty（更负）→ 都让重复词更难被选中
        logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
```

对**已经出现过的 token**（`torch.unique` 去重）做惩罚，让它们下次被选中的概率下降。`penalty=1.0` 表示不惩罚（默认），`>1` 才生效。

### 1.4 top-k 采样：只在「前 k 个最可能」里抽

```python
if top_k > 0:
    logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
```

先取分数最高的 k 个，`topk(...)[0][..., -1]` 是「第 k 高」的分数（门槛值），把所有低于门槛的 logits 设成 -inf（softmax 后概率为 0）。这样采样就只会在**top-k 个候选**里进行，砍掉长尾垃圾。

### 1.5 top-p（nucleus）采样：按「累积概率」动态截断

top-k 的缺陷：k 是**固定值**，但不同上下文的概率分布尖平不同。top-p 换成「**动态门槛**」：

```python
if top_p < 1.0:
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p   # 累积概率 > top_p 的砍掉
    mask[..., 1:], mask[..., 0] = mask[..., :-1].clone(), 0
    logits[mask.scatter(1, sorted_indices, mask)] = -float('inf')
```

从高到低排序 → 算累积概率 → 找到「累积概率刚好超过 top_p」的位置，**砍掉它及之后的**。这样：分布尖时保留少几个，分布平时保留多几个，是**自适应的截断**。

对比一句话：

| 策略 | 门槛类型 | 适合场景 |
|---|---|---|
| top-k | 固定「取前 k 个」 | 简单粗暴，k=50 之类 |
| top-p | 动态「累积概率 ≤ p」 | 主流默认，p=0.9~0.95 |

### 1.6 采样 vs 贪心（`do_sample` 开关）

```python
next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
```

- `do_sample=True`：**`torch.multinomial` 按概率随机抽**——每次可能抽到不同的词，输出有多样性。
- `do_sample=False`：**`argmax` 取分数最高者**——贪心解码，同样输入永远同样输出，确定但容易「顶到重复句式」。

---

## 2. KV Cache：为什么逐 token 生成能变快

### 2.1 没有缓存时的问题

自回归生成第 t 个 token 时，要对**前面所有 t 个 token** 做注意力。朴素做法每步都重新算全部历史：

```
生成 token1：算 [x0]                 → 1 次注意力
生成 token2：算 [x0, x1]             → 2 次
生成 token3：算 [x0, x1, x2]         → 3 次
... 生成第 n 个：算 n 次               ← 总共 O(n²) 的重复计算
```

历史部分的 K/V 明明上一步已经算过，却每步都被**重算一遍**，纯浪费。

### 2.2 缓存的思路：历史 K/V 只算一次

注意力计算需要的是每个 token 的 **K（键）和 V（值）**。自回归有一个铁律（阶段 1 §5 讲过）：**过去的 token 不会因为后面来了新 token 而改变自己的 K/V**（因果注意力，只看左边）。

于是可以把算过的 K/V 存下来，新 token 只需算自己的 k/v，再**拼到缓存末尾**：

```python
# Attention.forward（阶段 1 见过）
if past_key_value is not None:
    xk = torch.cat([past_key_value[0], xk], dim=1)   # 历史K + 新K
    xv = torch.cat([past_key_value[1], xv], dim=1)   # 历史V + 新V
past_kv = (xk, xv) if use_cache else None            # 存回缓存
```

配合 `MiniMindModel.forward` 里：

```python
start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
position_embeddings = (self.freqs_cos[start_pos:start_pos+seq_len], ...)  # RoPE 按 offset 取对位置
```

- `start_pos` = 已缓存的长度，RoPE 位置编码要从这个 offset 开始取（阶段 1 §9 的「时钟指针切片」）。
- `generate` 里 `input_ids[:, past_len:]` 让模型**每个 step 只输入 1 个新 token**，而非整段历史。

最终复杂度从 O(n²) 降到 **O(n)**，长文本生成快了几十上百倍。

### 2.3 代价：显存

KV Cache 是要占显存的（阶段 1 §4 强调过：长文本生成时真正吃显存的是 cache，不是模型权重）：

```web-idl
KV cache 显存 ∝ 层数 × 序列长度 × kv_heads × head_dim × 2(K和V) × 字节数
```

MiniMind 用 GQA（kv_heads=4 而非 8）就是为了把这份 cache 显存**砍半**，这也是阶段 1 §4 埋的伏笔——现在闭环了。

---

## 3. serve_openai_api.py：一个真实的推理服务

如果不用这个脚本，你平时在本地测试 MiniMind 只能这样用：

模式 A：纯本地脚本（如 `eval_llm.py`）

- 必须打开 VSCode 或黑漆漆的命令行终端；
- 每次输入问题，都得在终端里敲字，输出也在终端打印；
- **局限**：它是一个封闭孤岛，任何好看的聊天网页、桌面客户端、手机 App 都**无法连接它**。

模式 B：启动 `serve_openai_api.py`（本地微服务）

- 运行后，它会在你的电脑后台开一个本地端口（例如 `http://127.0.0.1:8000`）；
- 它遵循全球通用的 **OpenAI 标准协议（`/v1/chat/completions`）**；
- 模型依然完全跑在你自己的本地显卡或 CPU 上，**不花一分钱，数据不出本地**。

`scripts/serve_openai_api.py` 用 FastAPI 提供 `/v1/chat/completions` 接口，本质就是把 `generate` 包了一层：

```python
HTTP 请求 {messages, temperature, top_p, max_tokens, stream}
   │  ① 用 tokenizer.apply_chat_template 把 messages 压成 prompt（阶段 2 学过）
   ▼
model.generate(input_ids, do_sample=True, temperature, top_p, streamer=streamer)
   │  ② TextStreamer 逐 token 回调，边生成边推送给客户端（流式输出）
   ▼
tokenizer.decode(...) → 返回 JSON
```

### ① 请求变成模型输入

客户端发来的内容大致是：

```json
{
  "messages": [{"role": "user", "content": "你好"}],
  "temperature": 0.7,
  "top_p": 0.9,
  "max_tokens": 100,
  "stream": true
}
```

`messages` 是带角色的对话记录，但模型需要的是符合其聊天格式的 token 序列。`tokenizer.apply_chat_template(...)` 会按模板排列消息；如果调用时指定 `tokenize=True`，还会把结果转成可喂给模型的 `input_ids`。常见的 `add_generation_prompt=True` 则是在末尾标出“接下来轮到 assistant 回答”。

可以把这一步理解为：**把聊天记录排版成模型认识的题目。**

### ② 模型逐步生成答案

```python
model.generate(
    input_ids,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    max_new_tokens=100,
    streamer=streamer,
)
```

`generate` 根据已有的 `input_ids` 继续预测后续 token。`temperature` 和 `top_p` 控制采样方式，`max_tokens` 是请求侧的长度参数，服务脚本需要把它映射到实际传给 `generate` 的参数；具体是否叫 `max_new_tokens`，要以脚本实现为准。`streamer` 则接收生成过程中的输出。`do_sample=True` 的意思是：**生成下一个 token 时，按概率“抽取”一个，而不是每次都选概率最高的**

这里有个容易混淆的地方：**模型生成的是 token ID，不是直接生成 JSON。** 把 ID 转成人能读的文字，是 tokenizer／streamer 的解码工作。

### ③ 回复送回客户端

这一步取决于请求中的 `stream`：

| 模式            | 服务脚本怎么返回                                             | 你看到什么       |
| --------------- | ------------------------------------------------------------ | ---------------- |
| `stream: false` | 等生成结束，解码回复，再组成一次完整的 JSON 响应             | 等一下后看到全文 |
| `stream: true`  | streamer 将已可解码的文本片段交给队列，`StreamingResponse` 持续发送响应片段 | 回复逐渐出现     |

FastAPI 的 `StreamingResponse` 可以从生成器逐块发送内容；它**不会自动把每块内容变成 JSON**，流式响应的具体格式仍由服务脚本负责组织。 另外，`TextStreamer` 不保证严格“每生成一个 token 就显示一个字”：它会在文本片段可输出时调用 `on_finalized_text`，因此屏幕上的一块文本不一定恰好对应一个 token。

所以，你贴的最后一行 `tokenizer.decode(...) → 返回 JSON`，更准确地说是**非流式分支**；流式分支是在生成过程中不断解码并发送片段。整个过程仍是本地推理，只是多了一个让聊天客户端通过 HTTP 调用 MiniMind 的入口。

几个值得注意的点：

- **流式输出（streaming）**：`CustomStreamer` 继承 `TextStreamer`，每生成一个 token 就 `on_finalized_text` 把文本 push 到队列，HTTP 端用 `StreamingResponse` 边生成边发——用户能看到「打字机效果」，不必等全文生成完。
- **thinking/response 拆解**：`parse_response` 用正则把 ` thinking ... response` 两段拆成 `reasoning_content`（思考过程）和 `content`（正式回答），对应阶段 2 看到的 id=25/26 特殊 token。
- **参数贯通**：接口里的 `temperature`、`top_p`、`max_tokens` 一路透传到 `model.generate`，和你本地 `eval_llm.py --temperature ...` 是同一套。

---

## 4. 动手：固定 prompt，改超参看输出变化

用官方 `minimind-3` 权重（阶段 0 已跑通），固定同一 prompt，分别改参数观察：

```bash
# 贪心 vs 采样：temperature 极高近似贪心
python eval_llm.py --load_from ./minimind-3 --temperature 0.0 --top_p 0.95
python eval_llm.py --load_from ./minimind-3 --temperature 1.5 --top_p 0.95
python eval_llm.py --load_from ./minimind-3 --temperature 0.85 --top_p 1.0
python eval_llm.py --load_from ./minimind-3 --temperature 0.85 --top_k 5
```

预期观察：
- `temperature=0` → 输出确定，同一 prompt 每次一样；
- `temperature=1.5` → 更随机多样，可能文不对题；
- `top_k=5` → 可选词受限，口语化缺失、措辞偏「稳」；
- 固定 prompt 跑多次，`top_p` 越小、`temperature` 越低，重复度越高。

```
候选=#3
  temperature=1.5 (变平)       分布=['0.050', '0.104', '0.247', '0.344', '0.177', '0.079']  最大 
候选=#3

  [贪心] do_sample=False (argmax)，抽 10 次：
    3333333333
  [采样] do_sample=True (multinomial)，抽 10 次：
    5334332232

  top_k=2 后： ['-inf', '-inf', '2.500', '3.000', '-inf', '-inf']   <- 只剩前 2 个
  top_p=0.7 后： ['-inf', '-inf', '2.500', '3.000', '2.000', '-inf']   <- 累积够 0.7 就截断      

==================== 第 1 部分：真实模型对照 ====================
加载 minimind-3 ...
The following generation flags are not valid and may be ignored: ['temperature', 'top_p']. Set `TRANSFORMERS_VERBOSITY=info` for more details.

【贪心 do_sample=False】两次输出：相同
  seed=42   : '机器学习是人工智能的一个分支，它使计算机能够在不进行明确编程的情况下从数据中学习并改进其'
  seed=2024 : '机器学习是人工智能的一个分支，它使计算机能够在不进行明确编程的情况下从数据中学习并改进其'

【temp=1.5 top_p=0.95】两次输出：不同
  seed=42   : '<think>\n\n</think>\n\n机器学习是一种AI程序，使计算机能够从数据中学习和改进来改进
自身来执行'
  seed=2024 : '简单来说，机器学习是指通过对大量数据进行学习，从而对新的、未知的数据进行预测或决策。这种'

【temp=0.85 top_p=1.0】两次输出：不同
  seed=42   : '机器学习是人工智能的一个分支，它致力于使计算机能够从数据中学习并改进其性能，从而' 
  seed=2024 : '简单来说，机器学习就是让计算机通过数据自复制、学习和优化来完成任务，以实现对未知数据的'

【temp=0.85 top_k=5】两次输出：不同
  seed=42   : '机器学习是人工智能的一个分支，它致力于使计算机能够从数据中学习并改进其性能，从而' 
  seed=2024 : '简单来说，机器学习就是让计算机通过数据和经验，自动地从经验中学习，从而实现对未知数据的'

【temp=0.85 top_k=50】两次输出：不同
  seed=42   : '机器学习是人工智能的一个分支，它致力于使计算机能够从数据中学习并改进其性能，从而' 
  seed=2024 : '简单来说，机器学习就是让计算机通过数据自复制、学习和优化来完成任务，以实现对未知数据的'

【temperature=0.0 + do_sample=True】
  报错 -> `temperature` (=0.0) has to be a strictly positive float, otherwise your next token scores will be invalid. If you're looking for greedy decoding strategies, set `do_sample=False`.    
  -> 正确表达「贪心」应直接 do_sample=False，temperature 不再起作用。
```

---

## 5. 检验标准与面试自测

**检验标准**：能说出「贪心解码 vs 采样解码」的差异，以及 KV Cache 的加速原理。

贪心解码：每次选择概率最大的那个token

采样解码：随机选择 x 每一步根据**候选 token 的概率分布随机抽取**；不是所有 token 等概率。`temperature`、`top_p` 可以调整抽样分布或范围。

kv cache加速原理：将 kv 提前存到显存中，不用每次都计算注意力，只用算一次  x 复用历史 token 的 K、V，避免重复计算历史部分，但每步仍计算新 token 对上下文的注意力。

**自测题**：

1. temperature 越低，输出越……？为什么？ → 越确定（logits 被放大，softmax 变尖，近似 argmax）。
2. top-k 和 top-p 的区别？为什么 top-p 更主流？ → top-k 固定取前 k 个；top-p 按累积概率动态截断，能自适应分布尖平。
3. repetition_penalty 是干什么的？对正负 logits 分别怎么处理？ → 惩罚已出现过的 token；**正分数除以 penalty、负分数乘以 penalty。**
4. KV Cache 为什么把 O(n²) 降到 O(n)？缓存的是什么？ → 缓存历史 K/V，新 token 只算自己的 k/v 并拼接；因为因果注意力下历史 K/V 不变。

> 假设历史已有 3 个 token，缓存里保存了这一层的 `K₁…K₃` 和 `V₁…V₃`。处理第 4 个 token 时：
>
> 1. 计算新 token 的 `Q₄、K₄、V₄`，并把 `K₄、V₄` 加入这一层的缓存。
> 2. 用 `Q₄` 分别与 `K₁、K₂、K₃、K₄` 计算注意力分数，再经 softmax 得到权重。
> 3. 用这些权重对 `V₁、V₂、V₃、V₄` 加权求和，得到第 4 个位置的注意力输出。
>
> 可以简写成：
>
> $\text{输出}_4
> =
> \operatorname{softmax}\left(
> \frac{Q_4 [K_1, K_2, K_3, K_4]^\top}{\sqrt{d_k}}
> \right)
> [V_1, V_2, V_3, V_4]$
>
> 所以 **KV Cache 省掉的是历史 token 的 K、V 重算，不是省掉新 token 与历史上下文的注意力计算**。

1. 为什么长文本生成真正的显存瓶颈是 KV Cache 而不是权重？GQA 怎么缓解？ → cache 随序列长度线性增长；GQA 减少 kv_heads 直接砍半 cache。

---

> 阶段 4 通关。下一阶段（阶段 5 SFT）回答一个大问题：**为什么预训练模型只会「续写」、不会「对话」**，以及怎么用带标注的 QA 数据教会它「回答问题」。