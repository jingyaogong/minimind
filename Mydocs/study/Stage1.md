# 阶段 1：精读模型结构（保姆级笔记）

> 文件：`model/model_minimind.py`（约 290 行）
> 目标：不看代码，能画出从 `input_ids` 到 `logits` 的完整数据流。
> 每个类对应一个 LLM 关键概念，按代码从上到下的顺序逐个击破。

---

## 0. 先建立「整体画面」（读代码前必看）

整个模型可以看成**一个函数**：

```
input_ids  ──▶  MiniMindForCausalLM  ──▶  logits
 (B, L)                                     (B, L, vocab_size)
```

| 阶段     | 变量名                | 形状 (Shape)         | 内部装的数据    | 通俗含义                                                  |
| :------- | :-------------------- | :------------------- | :-------------- | :-------------------------------------------------------- |
| **输入** | `input_ids`           | `(B, L)`             | 整数（ID 编号） | B 个句子，每句长 L，每个位置存对应 token 在词表里的索引。 |
| **核心** | `MiniMindForCausalLM` | -                    | 神经网络层      | 提取上下文关系，输出每个位置的隐藏状态并投影回词表空间。  |
| **输出** | `logits`              | `(B, L, vocab_size)` | 浮点数（得分）  | B 个句子，每个位置上都对词表中所有词给出一个预测打分。    |

**具体案例演示**

假设我们要一次性输入两句话（B=2），分词后每句统一补齐为 3 个 token（L=3），词表总大小为 5000（vocab_size=5000）：

1. **构建输入**：`input_ids` 的形状为 `(2, 3)`。

   ```
   text句子 1: ["我", "爱", "你"]  -->  [101, 802, 305]
   句子 2: ["天", "气", "好"]  -->  [204, 512, 119]
   ```

2. **模型前向传播**：矩阵送入 `MiniMindForCausalLM` 计算。

3. **获取输出**：得到的 `logits` 形状为 `(2, 3, 5000)`。

   - 形状的第一维取 `[0]` 代表“句子 1”；
   - 第二维取 `[2]` 代表句子 1 的第 3 个位置（即“你”这个字对应的上下文）；
   - 第三维就是一个长度为 5000 的一维浮点数组：`logits[0, 2, :]`。数组中每一个数值代表词表里第 iii 个词紧接着“我爱你”后面出现的**倾向得分**。

后续代码只需对 `logits[0, -1, :]` 做 `softmax` 归一化或 `argmax` 贪心采样，即可选出下一个生成的字。

它内部只有三段：

```
input_ids
   │ 1. embed_tokens   （查表：token id → 768 维向量）
   ▼
 (B, L, 768)
   │ 2. 堆叠 8 个 MiniMindBlock   （自注意力 + FFN，反复提炼信息）
   ▼
 (B, L, 768)
   │ 3. lm_head   （768 维向量 → vocab_size=6400 个分数 = logits）
   ▼
 (B, L, 6400)   ← 每个位置都是「下一个 token」的概率分数
```

**关键直觉**：LLM 每算一步，输出的是**每个位置预测「下一个词」的分数**。位置 i 的 logits 是「看到第 i 个 token 后，第 i+1 个 token 是什么」的投票。

### 1. embed_tokens  

为了直观展示，假设我们将维度简化：批大小 B=1，句子长度 L=3，词表大小 vocab_size=6400，隐藏层维度设为 4（原理与 768 完全一致）。

1. 词表与权重矩阵状态

假设模型的嵌入矩阵 `embed_tokens.weight` 如下（形状为 `(6400, 4)`）：

```cpp
行索引 0 (token: "<pad>")  -> [ 0.01, -0.05,  0.12,  0.00]
行索引 1 (token: "我")      -> [ 0.85,  1.20, -0.45,  0.33]
行索引 2 (词元: "爱")      -> [-0.12,  0.94,  0.88, -0.51]
行索引 3 (词元: "代码")    -> [ 1.45, -0.32,  0.67,  1.10]
...
行索引 6399 (词元: "...") -> [ 0.02,  0.11, -0.08,  0.42]
```

2. 输入数据 input_ids

输入句子为 `"我 爱 代码"`，分词器给出的 ID 序列为：

```python
input_ids = [[1, 2, 3]]  # 形状为 (B=1, L=3)
```

3. 查表过程与输出

嵌入层执行查表操作：

- 对第 0 个位置的 ID `1`（"我"），取出第 1 行：`[0.85, 1.20, -0.45, 0.33]`
- 对第 1 个位置的 ID `2`（"爱"），取出第 2 行：`[-0.12, 0.94, 0.88, -0.51]`
- 对第 2 个位置的 ID `3`（"代码"），取出第 3 行：`[1.45, -0.32, 0.67, 1.10]`

最终得到的张量为：

```
python[
    [
        [0.85, 1.20, -0.45, 0.33],  # "我" 的 4 维特征向量
        [-0.12, 0.94, 0.88, -0.51],  # "爱" 的 4 维特征向量
        [1.45, -0.32, 0.67, 1.10],  # "代码" 的 4 维特征向量
    ]
]
```

形状成功从 `(1, 3)` 扩展为 `(1, 3, 4)`（在 MiniMind 实际代码中对应的就是 `(B, L, 768)`）。

### 2. 堆叠 8 个 MiniMindBlock 

**单个 MiniMindBlock 的内部构造**

每个 Block 内部主要包含两个子模块，并辅以残差连接与层归一化（RMSNorm/LayerNorm）：

**1. 因果自注意力机制（Causal Self-Attention）——负责“横向沟通”**

自注意力让句子中的词可以相互关注，因果掩码（Causal Mask）则强制模型**只能看当前词和前面的词**，严禁窥探后文。

- **计算过程**：每个位置的 768 维向量通过三个线性变换映射为查询（Q）、键（K）、值（V）向量。
- **权重计算**：当前词的 Q 与前面所有词的 K 计算点积得到注意力分数，经 Softmax 得到权重，再对 V 加权求和。
- **直观理解**：例如句子 `"苹果 很 好吃，我 喜欢 它"`，当处理到 `"它"` 时，自注意力机制会给前面的 `"苹果"` 分配极高的权重，将“苹果”的特征融合进“它”的位置。

**2. 前馈神经网络（FFN / MLP）——负责“纵向消化”**

自注意力只是把周围词的信息搬运了过来，FFN 则对每个位置的信息进行独立的非线性加工与知识记忆提取。

- **计算过程**：一般先将 768 维映射升维（例如升到 2048 维或 3072 维），经过 SwiGLU / SiLU 等激活函数激发非线性特征，再降维投影回 768 维。
- **直观理解**：相当于模型在独立消化刚刚收集到的上下文：“我已经知道‘它’指代‘苹果’了，结合‘好吃’，我现在要把这个表征调整为一种对水果的喜爱语义”。

**什么是“横向”与“纵向”**

一个批次的数据在经过模型时，形状是 `(B, L, 768)`。如果暂时抛开批次 BBB，每一句话就是一个长为 L、宽为 768 的二维表格：

```python
             ←──────── 768 个特征维度（纵向深挖） ────────→
位置 0 ("苹果"):  [ 0.12, -0.45,  1.20,  0.88, ...,  0.03 ]
位置 1 ("很")  :  [ 0.55,  0.10, -0.32,  0.41, ..., -0.19 ]
位置 2 ("好吃"):  [-0.08,  0.92,  0.74, -0.61, ...,  0.85 ]
   ▲
   │
序列维度 L（横向词与词沟通）
   │
   ▼
```

- **横向（跨 Token 轴，即 L 轴）**：指的是不同单词之间互相看、互相交流。
- **纵向（特征维度轴，即 768 维内部）**：指的是**单词和单词之间互不干涉**，每个单词只在自己的 768 维内部做特征变换与知识提取。

**3. 残差连接与归一化（Residual & Norm）——保证稳定**

Block 内部普遍采用 **Pre-Norm** 与 **加法残差**：
$$
x_{\text{out}} = x + \text{Attention}(\text{Norm}(x)) \\
x_{\text{final}} = x_{\text{out}} + \text{FFN}(\text{Norm}(x_{\text{out}}))
$$
直接相加的通路（Skip Connection）保证了梯度在 8 层网络中反向传播时不会衰减消失，允许浅层信息直接无损传递到深层。

---

## 1. MiniMindConfig —— 模型的「图纸」（超参表）

> 对应概念：超参组织。所有子模块都从这个 config 读尺寸，改 config 就能改模型规模。

对应 `minimind-3/config.json`，逐个参数讲：

| 参数 | 值 | 含义 |
|---|---|---|
| `hidden_size` (d_model) | 768 | 每个 token 的向量维度，贯穿全程 |
| `num_hidden_layers` | 8 | 堆 8 个 Block |
| `num_attention_heads` | 8 | 查询头数 q_heads |
| `num_key_value_heads` | 4 | KV 头数 kv_heads（< q_heads ⇒ GQA） |
| `head_dim` | 96 | 每个头的维度 = 768 / 8 |
| `intermediate_size` | 2432 | FFN 中间维度 = `ceil(768×π/64)×64` = 38×64 |
| `vocab_size` | 6400 | 词表大小（阶段 2 细讲 tokenizer） |
| `max_position_embeddings` | 32768 | 最长支持 32K 长度 |
| `rope_theta` | 1e6 | RoPE 基础波长（见 §3） |
| `tie_word_embeddings` | true | 输入 embedding 与输出 lm_head 共享权重 |
| `use_moe` | false | minimind-3 Dense 版不用 MoE（§7 是可选扩展） |

### 1.骨架尺寸与网络深度

`hidden_size (d_model) = 768`

- **通俗含义**：每个 token 在主干网络中的“身份证厚度”或特征维度 。在 Embedding、Attention 和残差连接的主线上，所有向量长度始终保持为 768 。[opendeep](https://opendeep.wiki/kvcache-ai/KTransformers/config-model-specific)
- **举例**：遇到单词 `"apple"`，模型会将其表示为一个长度为 768 的一维浮点数组 `[0.12, -0.45, ..., 0.88]`。

`num_hidden_layers = 8`

- **通俗含义**：模型的主干由 8 个一模一样的 Transformer 解码层纵向堆叠而成 。
- **举例**：信息加工分为 8 道工序。第 1–2 层识别短语搭配，第 3–5 层梳理代词指代，第 6–8 层推理深层逻辑与回答意图。

`vocab_size = 6400`

- **通俗含义**：模型自带词典的容量，即总共收录了 6400 个不同的子词或字符 。
- **举例**：词典只有 6400 个条目，编号为 `0` 到 `6399`。输入文本切分后只能映射到这个范围内的整数；最后 `lm_head` 输出的概率打分也是 6400 维 。

### 2.注意力机制参数

`num_attention_heads = 8`

- **通俗含义**：查询（Query）视角的切分数量，即并行的 8 个观察头 。
- **举例**：一句话中有 8 个侦探同时阅读，头 1 专门盯着主谓搭配，头 2 专门盯着情感词，头 3 专门盯着时态。

`num_key_value_heads = 4`

- **通俗含义**：键（Key）和值（Value）的投射头数 。这里小于查询头数（4 < 8），意味着启用了**分组查询注意力（GQA, Grouped-Query Attention）** 。
- **举例**：有 8 个提问者（Q），但只有 4 份资料库（KV） 。因此提问者 1 和 2 共享第 1 份资料库，提问者 3 和 4 共享第 2 份资料库。这样生成阶段每步保存的 KV Cache 显存直接减半，推理速度更快 。

`head_dim = 96`

- **通俗含义**：每个单独注意力头分配到的向量维度。
- **计算逻辑**：由 $\text{hidden\_size} / \text{num\_attention\_heads} = 768 / 8 = 96$计算得出 。每个头只在 96 维的子空间里做点积注意力计算。

### 3.前馈网络与位置编码

`intermediate_size = 2432`

- **通俗含义**：前馈网络（FFN/MLP）升维放大的隐藏层维度 。
- **计算背景**：在基于 SwiGLU 结构的现代模型中，FFN 通常扩张约 $\left[ \frac{8}{3}, \pi \right]$倍左右。公式 `ceil(768 * π / 64) * 64` 算出的 2432 是 64 的整数倍，便于现代 GPU 充分利用张量核心（Tensor Core）对齐加速计算 。
- **为什么 `intermediate_size = ceil(768×π/64)×64` 这么怪？**
  只是作者为了对齐硬件（64 的倍数）取的一个「深而窄」的经验值（Qwen 系风格），不必深究，记住「FFN 中间层 ≈ 3.2 倍 hidden_size」即可。
- **举例**：每个 token 的 768 维向量进入 FFN 时，先被拉伸到 2432 维做非线性激活与知识联想，消化后再压缩回 768 维输出 。

`max_position_embeddings = 32768`

- **通俗含义**：模型理论支持的最长上下文窗口（32K tokens） 。
- **举例**：包含提示词与生成文本在内，单次推理最长可以支持大约 3 万个 token 的长文档 。

`rope_theta = 1e6` (1,000,000)

- **通俗含义**：旋转位置编码（RoPE）的基础角频率基数 。
- **举例**：早期的 LLaMA 基础频率设为 `10000`，外推长文本时容易发生位置衰减混乱 。将 `rope_theta` 调大到 `1000000`（100 万）后，波长变长，低频维度震荡更缓慢，能够稳定支持数万 token 的长文本位置分辨 。

### 4.权重复用与模型结构设计

`tie_word_embeddings = true`

- **通俗含义**：输入嵌入矩阵（`embed_tokens`）与输出分类头矩阵（`lm_head`）**共享同一套物理权重参数** 。
- **举例**：
  - 如果不共享：输入层需要 `(6400, 768)` 约 490 万参数，输出层还需要 `(768, 6400)` 约 490 万参数；
  - 设为 `true`：两层共用同一个矩阵，输出时直接转置使用，总参数量省下约 490 万，显存占用更小 。

`use_moe = false`

- **通俗含义**：关闭混合专家架构（Mixture of Experts），采用传统的稠密网络（Dense） 。
- **举例**：在计算 FFN 时，每个 token 都会踏踏实实跑完完整的 2432 维网络，而不是将 token 动态路由分发给某个专门的“专家小网络” 。架构简单且训练更稳定。

**约 64M 参数是怎么算出来的**（粗略）：

- embed_tokens：6400 × 768 ≈ 4.9M
- 每层 Attention（q/k/v/o 四个线性层）：768×768 + 768×384 + 768×384 + 768×768 ≈ 1.77M
- 每层 FFN（gate/up/down）：768×2432 × 3 ≈ 5.6M
- 8 层合计 ≈ 59M + embedding 4.9M ≈ **64M** ✓（GPT-3 的 1/2700）

---

## 2. RMSNorm —— Pre-Norm 归一化

> Root Mean Square Normalization，均方根归一化
>
> 对应概念：为什么 LLM 用 RMSNorm 而不是 LayerNorm。
>
> 核心作用是**将输入向量的数值尺度约束在稳定范围内，防止深层网络训练时数值爆炸，同时比传统归一化速度更快** 。

```python
class RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-5):  # dim：特征维度，在 MiniMind 中对应 hidden_size = 768。
        self.weight = nn.Parameter(torch.ones(dim)) # 一个形状为 (768,) 的可学习参数（全 1 初始化） 。
    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)
    
# x.pow(2)：将向量中的每个数字先算平方（$x^2$） 。
# .mean(-1, keepdim=True)：在最后一个维度（768 维内部）求均值，算出平均平方大小 。
# torch.rsqrt(...)：倒数平方根，直接计算 $\frac{1}{\sqrt{\cdot}}$。在 GPU 底层，乘倒数开方比先算 sqrt 再做除法高效得多。
# .type_as(x)：计算完毕后，将结果恢复为输入时的原始数据类型（例如还原成 BF16），交付给后续的网络模块。
```

**LayerNorm（你熟悉的）**：

```
y = (x - μ) / σ · γ + β     # 减均值、除标准差，再缩放 + 平移
```

**RMSNorm（LLM 用的）**：

```
y = x / RMS(x) · γ          # 只除以「均方根」，不减均值、不做平移
RMS(x) = sqrt(mean(x²) + ε)
```

**为什么要换？**

在传统的 `LayerNorm` 中，归一化包含两件事：

1. **去中心化（减去均值 $\mu$）**：把分布的中心平移到 0 。
2. **缩放（除以标准差 $\sigma$）**：把波动尺度缩放到 1 。

RMSNorm 原论文（Zhang & Sennrich）发现，**“减均值”这个平移操作对神经网络的稳定其实可有可无，真正起作用的是缩放操作** 。

因此 RMSNorm 直接砍掉了减均值的步骤，只除以均方根（RMS） ：

- **公式对比**：
  $$
  \text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta\\
  \text{RMSNorm}(x) = \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}} \odot \text{weight}
  $$

- **收益**：省去了计算均值、减均值的两次全局遍历和中间缓存，计算速度快了 10%～50%，同时参数中也不再需要偏置项 $\beta$ 。

- 减均值这一步对训练帮助有限，砍掉后**省一次张量归约，更快**；
- 代码里 `torch.rsqrt` = 开方取倒数，一步到位，比「先 sqrt 再除」快。

**「Pre-Norm」**指归一化放在注意力/FFN **之前**（对比原始 Transformer 的 Post-Norm 放在残差之后）。Pre-Norm 让梯度传播更稳、更好训，是几乎所有现代 LLM（GPT-2 起）的选择。看 §8 的组装方式就能对上。

---

## 3. RoPE —— 旋转位置编码

> 对应概念：相对位置信息如何编码，为何支持长度外推。

**先想一个问题**：Attention 是 `q·k` 的点积，本身**对 token 顺序完全无感知**——「猫追狗」和「狗追猫」的注意力分数会一样。所以必须显式把「位置」注入进去。

**老办法（绝对位置编码）**：给每个位置 m 一个固定的向量，直接加到 embedding 上。缺点：位置向量是「绝对」的，训练没见过的长度（外推）效果差。

**RoPE 的核心思想**：不把位置「加」到向量上，而是把 q、k 向量在二维平面里**旋转一个角度**，角度大小与位置 m 成正比。神奇的性质：

假设你有两个词向量：

- 词 1 在第 2 个位置（比如 `"猫"`），它的查询向量是 $\vec{q}$。
- 词 2 在第 5 个位置（比如 `"跑"`），它的键向量是 $\vec{k}$。

如果什么位置处理都不做，直接算点积： $\text{Score} = \vec{q} \cdot \vec{k}$

这个点积结果完全只取决于“猫”和“跑”本身的词义向量，**完全不知道它们在句子中隔了几个字** 。哪怕把“跑”挪到第 100 个位置，点积结果也分毫不差，这显然不合理 。

**旋转的设计：把“位置”变成“物理旋转角度”**

RoPE 的核心设计是：**每个词所处的绝对位置编号，决定了它的向量要在二维平面上被逆时针旋转多大角度** 。

假设规定：**每往后挪 1 个位置，向量就逆时针转 $10^\circ$**。

1. **处理第 2 个位置的词（$m = 2$）**：
   - 它的向量 $\vec{q}$ 原本指向某个方向。
   - 因为在位置 2，我们把 $\vec{q}$ 逆时针旋转：$2 \times 10^\circ = 20^\circ$。
   - 得到旋转后的新向量 $\vec{q}_{\text{rot}}$。
2. **处理第 5 个位置的词（$n = 5$）**：
   - 它的向量 $\vec{k}$ 原本指向另一个方向。
   - 因为在位置 5，我们把 $\vec{k}$ 逆时针旋转：$5 \times 10^\circ = 50^\circ$。
   - 得到旋转后的新向量 $\vec{k}_{\text{rot}}$。

**关键一步：旋转后计算点积会发生什么？**

现在计算旋转后的点积 $\vec{q}*{\text{rot}} \cdot \vec{k}*{\text{rot}}$ ：

1. **旋转不会改变向量的长度**：向量只是换了方向，模长完全不变 。

2. **两者的夹角发生变化**：

   - 原来两个向量自身的语义夹角假设为 $\theta_{\text{语义}}$。

   - $\vec{q}$ 被转了 $20^\circ$，$ \vec{k}$ 被转了 $50^\circ$。

   - 旋转之后，它们之间的新夹角变成了：

     $\text{新夹角} = \theta_{\text{语义}} + (20^\circ - 50^\circ) = \theta_{\text{语义}} - 30^\circ$

3. **几何结论**：
   这多出来的差值 $-30^\circ$，来自于 $(2 - 5) \times 10^\circ$，**恰好代表它们相差了 3 个位置（相对距离 $m - n$）** ！

如果这两个词是出现在第 100 个位置和第 103 个位置：

- 一个转 $1000^\circ$，另一个转 $1030^\circ$；
- 它们旋转后的夹角差依然是 $1000^\circ - 1030^\circ = -30^\circ$ 。

这就是为什么说**绝对位置（100 和 103）被相减抵消了，点积结果里自然烙印上了“它们相隔 3 格”这一纯粹的相对距离信息** 。

**为什么比喻成“时钟指针”**

向量有 96 维（每个头），两两一组可以看作 48 个二维平面。每个平面里都在进行这样的旋转，但**每个平面的转动齿轮速度不一样**：

- **秒针平面（高频）**：每隔 1 个位置转 $60^\circ$。只要两个词稍微隔开两三个字，指针夹角就会发生剧烈变化。这让模型能精确敏锐地捕捉**紧挨着的字词搭配**（例如“人工”和“智能”）。
- **时针平面（低频）**：每隔 1 个位置只转 $0.01^\circ$。两个词相差几百甚至上千个字时，这个指针才慢慢看出角度差别。这让模型能识别**跨段落、跨章节的长距离因果关系**。

模型正是通过这几十组转速快慢不同的“指针夹角差”，在点积中同时兼顾了“局部词法”与“全局篇章结构” 。

**代码拆解**：

```python
def precompute_freqs_cis(dim, end, rope_base=1e6, rope_scaling=None):
    # 1. 频率：第 i 个维度对，频率 = 1 / (theta^(2i/dim))
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[:dim//2] / dim))
    # 2. 位置 t：0 ~ end-1
    t = torch.arange(end)
    # 3. 外积：每个(位置, 维度对)得到一个角度 θ = t * freq
    freqs = torch.outer(t, freqs)
    # 4. 返回 cos/sin 表（前半和后半各复制一遍，用于 rotate_half）
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin):
    def rotate_half(x):  # 把向量前后两半交换，且前半取负
        return torch.cat((-x[..., x.shape[-1]//2:], x[..., :x.shape[-1]//2]), dim=-1)
    q = q * cos + rotate_half(q) * sin   # 旋转公式 freqs_cos,cos/sin 表
    k = k * cos + rotate_half(k) * sin
    return q, k
```

### 1. 预计算每个位置该转多大角度（precompute_freqs_cis）

```python
# 1. 不同的特征维度对应不同的旋转齿轮（快慢不同）
freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[:dim//2] / dim))
# 2. 0 到 end-1 的所有 token 位置
t = torch.arange(end)
# 3. 外积：每个位置乘以各自齿轮的频率，得到旋转总角度矩阵
freqs = torch.outer(t, freqs)
```

**齿轮速度差异**：一个头有 96 维（48 对二维平面），前几个维度是“秒针”（转速极快，对相距 1-2 个字的短距离极度敏感），最后几个维度是“时针”（转速极慢，用来感知几千字的大跨度）。

**外积操作**：`t` 是行向量（位置 $0, 1, 2...$），`freqs` 是列向量（各维度的角速度）。二者做外积，直接把“每一个位置在每一个维度上该转多大角度”批量算好了。

**为什么是“48 对二维平面”**

在初高中几何中，“旋转角度 $\theta$”只能在**二维平面**（$x-y$ 坐标系）里清晰定义：
$$
\begin{bmatrix} 
x_{\text{new}} \\ 
y_{\text{new}} 
\end{bmatrix} 
= 
\begin{bmatrix} 
\cos\theta & -\sin\theta \\ 
\sin\theta & \cos\theta 
\end{bmatrix} 
\begin{bmatrix} 
x \\ 
y 
\end{bmatrix}
$$
但现在每个注意力头的向量有 **96 维**。我们无法在一个 96 维的空间里随手画一个单一的角度 $\theta$ 来旋转它。

RoPE 的做法是**分而治之（两两配对）**：
把 96 维切成 48 组，每两个连续的维度组成一个独立的二维子平面 ：

- 第 1 组（维度 0 和 1）：构成**平面 1**
- ...
- 第 48 组（维度 94 和 95）：构成**平面 48**

每一个平面内只有 2 个数字 $(x_i, y_i)$，相当于在这个平面坐标系里画了一根**二维指针**。

当同一个 token 往后移动 1 个位置（位置从 $t$ 变成 $t+1$）时，这 48 根指针都会旋转，但**代码为这 48 个平面分配了完全不同的“角速度（频率）”** 。

### 2.执行向量旋转（`apply_rotary_pos_emb`）

```python
def rotate_half(x):
    # 将 [x1, x2] 变换成 [-x2, x1]
    return torch.cat((-x[..., x.shape[-1]//2:], x[..., :x.shape[-1]//2]), dim=-1)

q = q * cos + rotate_half(q) * sin
k = k * cos + rotate_half(k) * sin
```

- **平面旋转公式**：平面上一个点 $(x, y)$ 旋转 $\theta$ 角，新坐标是 $(x\cos\theta - y\sin\theta, ; y\cos\theta + x\sin\theta)$。

- **拆开写等价于**：

  $(x, y) \cos\theta + (-y, x) \sin\theta$

  代码里的 `rotate_half` 就是负责把后半段加上负号搬到前半段，制造出 $(-y, x)$ 的形态，再跟 `sin` 相乘，**一行代码完成全批次并行的高维旋转**，效率极高。

**`rope_theta = 1e6` 和 YaRN**：
- theta 是「基础波长」，决定不同维度的频率衰减速度。低频维度（θ 小）对位置敏感，高频维度对位置不敏感。
- YaRN 的 trick：外推时把**高频维度压缩**（除以 factor），低频维度不动，这样短距离位置不变、长距离也能区分。代码里那段 `ramp` 就是「线性过渡带」，让压缩只作用于高频部分。**初学阶段不要求手推 YaRN**，知道「RoPE 天生适合外推 + YaRN 进一步优化」即可。

---

## 4. GQA（分组查询注意力）—— repeat_kv

> 对应概念：为何 kv_heads < q_heads 能省显存。

三种注意力头配置：

| 类型 | q 头 | kv 头 | 说明 |
|---|---|---|---|
| MHA（多头） | 8 | 8 | 每对 q 有自己的 kv |
| MQA（多查询） | 8 | 1 | 所有 q 共享 1 组 kv，最省但质量略降 |
| **GQA（分组）** | 8 | 4 | 折中：每 2 个 q 共享 1 组 kv ✅ 本项目 |

minimind-3：`num_attention_heads=8, num_key_value_heads=4`，所以 `n_rep = 8/4 = 2`。

很多人误以为大模型推理最耗显存的是模型权重，其实在多轮对话或长文本生成中，**真正把显存撑爆的是 KV Cache（键值缓存）**。

在自回归生成时，模型每吐出一个字，为了不重复计算前面所有字，必须把历史所有 token 的 $K$ 和 $V$ 向量存留在显存里：
$$
\text{KV Cache 显存} \propto \text{层数} \times \text{序列长度} \times \text{kv\_heads} \times \text{每个头的维度}
$$
如果上下文长达数万字、并发 batch 很大，KV Cache 会占用几十上百 GB 显存。

**为什么省显存？** 关键在**推理的 KV Cache**（见 §5）：KV Cache 要存每一层、每个 kv 头的 K 和 V。kv 头从 8 砍到 4，cache 直接**省一半**。同时 k/v 投影矩阵也更小（`768×384` 而非 `768×768`）。

**`repeat_kv` 的作用**：q 有 8 个头，kv 只有 4 个头，做点积前必须把 kv **复制 2 份**对齐：

```python
def repeat_kv(x, n_rep):  # x 的原始形状: (B, L, 4, 96)
    if n_rep == 1: 
        return x
    
    # 1. 插维: 在头数后面插一个维度变成 (B, L, 4, 1, 96)
    # 2. 扩展: 把那个 1 扩展为 n_rep=2，变成 (B, L, 4, 2, 96)
    # 3. 展平: 合并最后两个维度，变成 (B, L, 8, 96)
    return (x[:, :, :, None, :]
             .expand(B, L, 4, n_rep, 96)
             .reshape(B, L, 4 * n_rep, 96))
```

注意 `expand` 是**共享内存的视图**，不真复制数据，所以几乎零开销。

**为什么只存 K 和 V，坚决不存 Q**

自回归（因果）模型有一个铁律：**后面的词能看前面的词，但前面的词绝对不能偷看后面的词（因果掩码 Causal Mask） 。**

现在假设模型正在逐字生成一句话：`"我" -> "爱" -> "写" -> "代" -> "码"`。

1. **Q 为什么是一次性的（用完即弃）**

- 当模型在生成 `"写"` 的时候：它拿的是**当前词 `"写"` 的 $Q_{写}$**，去问前面的所有字 。
- 一旦 `"写"` 生成完毕，下一步要生成 `"代"` 了：
  - 此时需要用的是**全新生成的 $Q_{代}$** 。
  - 过去的 $Q_{我}$、$Q_{爱}$ 还会有人用吗？**永远不会了** 。
  - 因为因果掩码规定：早期的字不能回头向未来的字提问，历史的 Q 向量在生成当前步时已经完成了历史使命，留着只会白白占用宝贵的显存 。

2. **K 和 V 为什么必须永久保存（反复复用）**

- 当生成 `"爱"` 时：需要看 `"我"` 的资料（读取 $K_我, V_我$） 。[huggingface](https://huggingface.co/blog/atharv6f/kv-cache-basics)
- 当生成 `"写"` 时：需要看 `"我"` 和 `"爱"` 的资料（读取 $K_我, V_我$ 以及 $K_爱, V_爱$） 。[huggingface](https://huggingface.co/blog/atharv6f/kv-cache-basics)
- 当生成 `"代"` 时：需要看 `"我"、"爱"、"写"` 的资料 。
- 当生成 `"码"` 时：依然要看前面所有字的资料 ！

可以清楚看到：**任何一个词的 K 和 V 一旦计算出来，在后续生成无论第 10 个词、第 100 个词还是第 10,000 个词时，都必须一次又一次地被拿出来比对（查 K）并提取内容（乘 V） 。**

---

## 5. Attention —— 因果注意力 + KV Cache

> 对应概念：`past_key_value` 与 `attention_mask` 的作用。这是阶段 1 的重头戏。

$$
\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V
$$

```python
def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
    # 1. 三个投影（q 头数≠kv 头数，体现 GQA） 输入向量进入三个全连接层。
    xq = self.q_proj(x)  # (B, L, 8×96)
    xk = self.k_proj(x)  # (B, L, 4×96)
    xv = self.v_proj(x)  # (B, L, 4×96)
    # 2. reshape 成多头 + QK-Norm + RoPE
    xq = xq.view(B, L, 8, 96); xk = xk.view(B, L, 4, 96); xv = xv.view(B, L, 4, 96)
    xq, xk = self.q_norm(xq), self.k_norm(xk)   # Qwen 系的 QK-Norm
    xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
    # 3. KV Cache：把「历史 K/V」拼到当前 K/V 前面
    if past_key_value is not None:
        xk = torch.cat([past_key_value[0], xk], dim=1)
        xv = torch.cat([past_key_value[1], xv], dim=1)
    # 4. 计算注意力
    #    - flash 分支：交给 F.scaled_dot_product_attention（融合 kernel）
    #    - 手动分支：scores = q·k^T / √d，加因果 mask，softmax，乘 v
```

### 5.1 因果 mask（训练时的关键）

训练时一次把整句喂进去，但位置 i 的预测**只能看它之前的 token**（不能偷看未来）。做法：构造上三角 -inf 矩阵加到 score 上：

```python
scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), -inf).triu(1)
# triu(1) = 主对角线以上全 1 的矩阵，加到 score 上等于把「未来」位置屏蔽成 -inf
```

softmax 之后 -inf 变成 0，未来位置权重归零。这就是 Decoder-Only 的「只看左边」。

### 5.2 KV Cache（推理时的关键）

自回归生成时，第 t 步只算**一个**新 token，但要对**整段历史**做注意力。不缓存的话，每生成一个词都要把前面所有词重新算一遍 K/V，复杂度 O(L²)。

KV Cache 的解法：把已经算过的 K/V 存下来，新 token 只需算自己的 q/k/v，把新 k/v **拼到 cache 末尾**即可：

```
第 t 步输入只有 1 个新 token
   └▶ 它的 q 要对「cache 里的历史 K + 自己的 K」做点积
   └▶ 算完把 K、V 存回 cache
```

代码里 `past_key_value = (历史K, 历史V)`，`start_pos`（§9）就是 cache 长度。**这就是「为什么逐 token 生成能变快」的答案**——阶段 4 会再展开。

**为什么要将历史 KV 拼到当前 KV 前面**

代码中的这一段，是自回归推理时 **KV Cache（键值缓存）机制的代码体现**：

```python
if past_key_value is not None:
    xk = torch.cat([past_key_value[0], xk], dim=1)
    xv = torch.cat([past_key_value[1], xv], dim=1)
```

其中 `dim=1` 代表的是**序列长度维度（$L$ 轴）**。

**核心原因：当前字必须能够检索全部历史字**

假设你输入了“中国”，模型要开始生成后面的字：

1. **第一步生成（生成“首”）**：
   - 输入长度 $L=2$（“中”、“国”），算出了它们的 $K_{中国}$ 和 $V_{中国}$；
   - 模型把它们保存到 `past_key_value` 中。
2. **第二步生成（生成“都”）**：
   - 此时为了省计算，输入给模型的只有刚刚吐出来的新字——“首”（即当前输入长度 $L=1$）；
   - 代码执行第 1 步，算出来的 `xk` 和 `xv` 仅仅包含“首”这**单个字**的向量；
   - 但因果注意力机制要求：**“首”在思考时，必须能够看到前面所有的上文（“中”、“国”）**！
   - 如果不拼接，“首”的查询向量 $Q_{首}$ 就只能和自己的 $K_{首}$ 做点积，模型会瞬间失忆，完全不知道上文写了什么；
   - 因此，必须通过 `torch.cat` 把缓存里的 `[K_中, K_国]`（历史）和当前刚算出的 `[K_首]` 沿时间轴拼在一起，变成 `[K_中, K_国, K_首]`。

拼接完毕后，$Q_{首}$ 就能同时与“中、国、首”三个位置比对相关性，从而准确预测出下一个字是“都”。

### 5.3 `attention_mask` 的作用

用于**批量 padding**：不同句子长度不同，短句后面 pad 的位置要屏蔽。

代码 `scores += (1.0 - mask) * -1e9` 把 pad 位置打成 -inf。注意它和因果 mask 是两回事：因果 mask 挡「未来」，attention_mask 挡「padding」。

`attention_mask` 的核心任务就是“人工静音”：在批量处理长短不一的句子时，把那些为了凑整而强行填充的无意义占位符（`<pad>`）彻底屏蔽掉，防止它们污染正常文本的语义 。

### 5.4 QK-Norm（细节）

$$
\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V
$$

在注意力机制中，**Q 和 K 是用来算“乘积（匹配度）”的，而 V 只是被动地“按比例加和” 。**

引发训练不稳定和数值爆炸的罪魁祸首是 **Softmax 之前的指数放大效应**，这完全是由 Q 和 K 的点积一手造成的，跟 V 没有任何关系 。

代码里有 `self.q_norm` / `self.k_norm`（RMSNorm 作用于每个头的 96 维）。这是 Qwen2/3 的改进：对 q、k 各自归一化，让注意力分数更稳定、利于长序列训练。**知道它的存在和目的即可**。

**对比**

| 维度               | Pre-Norm（宏观大门卫）                                       | QK-Norm（微观内保镖）                                        |
| :----------------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| **所处位置**       | 在 `MiniMindBlock` 的**最外层入口**                          | 在 `Attention` 模块的**最核心深处**                          |
| **归一化对象**     | 输入给整个子模块的整条向量 $x$（全长 768 维）                | 分头投影出来的查询向量 $q$ 和键向量 $k$（每个头 96 维）      |
| **归一化时机**     | 在进入自注意力和 FFN 之前                                    | 在 $q$ 和 $k$ 做点积（乘法）之前                             |
| **主要解决的问题** | 防止深层网络反向传播时**梯度消失或爆炸**，保证残差主干干净通畅 | 防止 $q$ 与 $k$ 点积后的分数过大，导致 **Softmax 饱和、溢出和 Loss 突刺** |

---

## 6. FeedForward —— SwiGLU

> 对应概念：与标准 FFN 的差异。

**你熟悉的原始 Transformer FFN**：

```py
FFN(x) = W2 · ReLU(W1 · x + b)      # 升维 → 激活 → 降维
```

**两步流程**：先用一个大矩阵 $W_1$ 把 768 维升维到比如 3072 维，过一个激活函数（如 ReLU），再用 $W_2$ 压缩回 768 维 。

**弊端（一刀切）**：ReLU 函数的逻辑是 $\max(0, z)$。如果某个特征小于 0，直接“咔嚓”一刀切成 0；如果大于 0，原封不动放行。它的控制非常生硬，特征要么完全死掉，要么完全不受约束地冲过去 。

**SwiGLU（本项目）**：

代码公式为 ：
$$
\text{Output}
=
W_{\text{down}}
\left(
\operatorname{SiLU}\!\left(W_{\text{gate}} x\right)
\odot
\left(W_{\text{up}} x\right)
\right)
$$

```python
def forward(self, x):
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

```
               ┌─ gate_proj(x) ──▶ 过 SiLU 激活 ──▶ 算出「放行系数」(门) ──┐
输入 x (768维) ┤                                                            ├──▶ 逐元素相乘 ──▶ down_proj ──▶ 输出 (768维)
               └─ up_proj(x)   ──▶ 不做激活     ──▶ 产出「候选知识」(值) ──┘
```

1. `up_proj(x)`：候选知识分支（值分支）

- 通过矩阵把 768 维升维到 2432 维。

2. `gate_proj(x)` + `SiLU`：智能水龙头（门控分支）

- 另一组独立的权重把 768 维同样升到 2432 维，但随后立即送进 **SiLU** 激活函数（$\text{SiLU}(z) = z \cdot \sigma(z)$） 。
- SiLU 是一条极其平滑的曲线：
  - 当 $z$ 很负时，输出接近 0（关紧阀门） ；
  - 当 $z$ 很正时，输出成倍放大（火力全开放行） ；
  - 它的输出是一个**平滑连续的动态缩放系数** 。

**为什么比标准 FFN 好？**
「门控」让网络能**选择性**地放行信息：`silu(gate)` 输出 0~∞ 的权重，和 `up` 相乘 = 对信息做加权。GLU 系列（尤其 SwiGLU）被证明在同等参数量下效果更优，是 LLaMA/Qwen 系列的标配。

---

## 7. MOEFeedForward —— MoE（稀疏专家，minimind-3 Dense 版未启用）

> 对应概念：top-1 routing 如何计算。这是扩展知识，`use_moe=False` 时不走这里。

思想：把单个 FFN 换成 **N 个专家 FFN**，每个 token 只由 router 选中的 top-k 个专家处理（稀疏激活）。

```python
def forward(self, x):
    scores = F.softmax(self.gate(x_flat), dim=-1)          # 路由打分：每个专家一个概率
    topk_weight, topk_idx = torch.topk(scores, k=num_experts_per_tok)  # 选 top-1
    topk_weight = topk_weight / topk_weight.sum()           # 归一化权重
    for i, expert in enumerate(self.experts):
        mask = (topk_idx == i)                              # 哪些 token 选中了专家 i
        y.index_add_(0, token_idx, expert(x[token_idx]) * weight)   # 累加各专家输出
```

- **好处**：总参数量很大（N 个专家），但每个 token 只激活 k 个，**计算量 ≈ 只跑一个 FFN**。这就是 Mixtral、DeepSeek 等的「大参数、低计算」思路。
- `aux_loss`：负载均衡损失，防止所有 token 都挤到同一个专家上（否则其他专家白训）。

### 1. 分诊台打分：`self.gate(x)`

```python
scores = F.softmax(self.gate(x_flat), dim=-1)  # 形状: (总 token 数, 专家总数 N)
```

- `self.gate` 是一个极小的线性前向层（分诊台护士） 。
- 输入当前 token 的 768 维向量，输出对 $N$ 个专家的打分，经 Softmax 转换成概率分布 。
- **举例**：如果有 4 个专家，输入词 `"Python"`，门控网络算出的概率可能是 `[0.05, 0.85, 0.08, 0.02]`，说明专家 1（负责编程）的契合度最高。

### 2. 挑出第 1 名：`torch.topk`

```python
topk_weight, topk_idx = torch.topk(scores, k=1)  # 挑出得分最高的一个专家
topk_weight = topk_weight / topk_weight.sum()     # 归一化权重
```

- `topk_idx`：记录选中的专家编号（例如索引 `1`）。
- `topk_weight`：该专家的置信度权重（在 Top-1 场景下归一化后就是 1.0；在 Top-2 场景下就是两个专家的相对占比加权） 。

### 3. 专家干活与结果组装：`index_add_`

```python
for i, expert in enumerate(self.experts):
    mask = (topk_idx == i)  # 看看全 Batch 里哪些 token 被分配到了第 i 个专家
    # 把这些 token 抽出来送给专家 i 处理，算完后按原位置写回结果张量 y
    y.index_add_(0, token_idx, expert(x[token_idx]) * weight)
```

- 并不是每个 token 把 4 个专家都跑一遍，而是把分配给“专家 1”的 token 打包一起扔给专家 1 处理，分配给“专家 2”	的扔给专家 2；
- 最后按原始顺序缝合拼接起来，**计算量仅仅相当于跑了一个标准 FFN** 。

在标准的因果模型里，每一个 Block 内部都由两部分构成：

$\text{Block} = \text{Attention（负责沟通）} + \text{FFN（负责知识思考）}$

**MoE 改动的地方永远是 FFN，而不是 Attention，也不是整个 Block ：**

- **原来的普通模型（Dense）**：每个 Block 内部只塞了 **1 个** FFN，所有 token 都得跑这个 FFN 。
- **启用 MoE 的模型**：依然是 8 个 Block，但**把每个 Block 里面的那单个 FFN，换成了 8 个并排的 FFN（8 个候选专家）** ；当 token 来到当前 Block 的 FFN 这一步时，Router 只挑 1 个 FFN 来跑，跑完后继续送到下一个 Block 。

> Attention 里的 8 个头确实各自有分工（比如头 1 抓主谓、头 2 抓指代、头 3 抓时态） ，这一点直觉上很像“多位专家”。
>
> 但它们依然不是 MoE 的原因在于：**没有“门控路由（Routing）”与“稀疏跳过（Sparsity）” 。**
>
> - 在标准 Attention 中，不管输入的字是汉字、英文、标点符号还是数字代码，**所有的 8 个头必须老老实实全量计算** ；
> - 算力没有节省哪怕一点点；
> - 而 MoE 最具颠覆性的本质是：**大参数、低计算（用 Router 动态决定谁干活、谁睡觉） 。**

---

## 8. MiniMindBlock —— Decoder Block 组装

> 对应概念：Pre-Norm + 残差连接的组装方式。至此所有零件到齐，开始拼装。

<img src="https://raw.githubusercontent.com/i37532/PicGo_PictureHome/main/img/097fcb59-3059-56f5-aa08-e58f58430b34.jpg" alt="img" style="zoom:150%;" />

```python
def forward(self, hidden_states, position_embeddings, past_key_value, use_cache, attention_mask):
    residual = hidden_states                         # ① 保存残差
    hidden_states, present_kv = self.self_attn(
        self.input_layernorm(hidden_states),         # ② Pre-Norm（先归一化再注意力）
        position_embeddings, past_key_value, use_cache, attention_mask
    )
    hidden_states += residual                        # ③ 残差连接
    hidden_states = hidden_states + self.mlp(
        self.post_attention_layernorm(hidden_states) # ④ 第二个 Pre-Norm + FFN + 残差
    )
    return hidden_states, present_kv
```

**逐行详细解读**

```python
def forward(self, hidden_states, position_embeddings, past_key_value, use_cache, attention_mask):
```

- `hidden_states`：当前层的输入张量，形状为 `(B, L, 768)`。
- `position_embeddings`：提前算好的 RoPE 旋转角度表（`cos`, `sin`）。
- `past_key_value`：上一步缓存的 KV Cache（用于加速推理）。

### 第一段：自注意力与残差融合（前半程）

```python
residual = hidden_states                         # ① 保存残差
```

- **动作**：用一个局部变量 `residual` 把刚刚送进来的原始特征**原汁原味地备份一份** 。
- **目的**：稍后 Attention 算出来的是“补充的增量信息”，需要和这份原始信息相加 。

```python
    hidden_states, present_kv = self.self_attn(
        self.input_layernorm(hidden_states),         # ② Pre-Norm（先归一化再注意力）
        position_embeddings, past_key_value, use_cache, attention_mask
    )
```

- **`self.input_layernorm(...)`**：在进入自注意力之前，先用 RMSNorm 将 768 维做一次归一化（Pre-Norm），把数值波动范围缩放到 1 上下，保证送给 Attention 的输入稳定规整 。
- **`self.self_attn(...)`**：执行前面讲过的 GQA、RoPE 旋转、QK-Norm 以及注意力加权计算 。
- **输出返回两个东西**：
  - `hidden_states`：Attention 算出来的上下文新特征 ；[nnsight](https://nnsight.net/vllm/locations/)
  - `present_kv`：当前这一步更新后的最新 KV Cache（供下一轮推理继续用） 。

```python
hidden_states += residual                        # ③ 残差连接
```

- **动作**：把 Attention 计算出来的特征增量，**直接加回**刚才备份的原始特征上：

  $x_{\text{new}} = x_{\text{old}} + \text{Attention}\bigl(\text{Norm}(x_{\text{old}})\bigr)$

- **物理意义（高速公路）**：原始信息不会丢失；反向传播时，梯度有一条直通的“恒等映射通路（Identity Path）”直接向后传递，完全绕开注意力层的复杂矩阵，即使网络堆到几十层也不会发生梯度消失 。

### 第二段：前馈网络与残差融合（后半程）

```python
    hidden_states = hidden_states + self.mlp(
        self.post_attention_layernorm(hidden_states) # ④ 第二个 Pre-Norm + FFN + 残差
    )
```

这行代码将三个操作浓缩在了一起，逻辑与前半段完全对仗 ：

1. **第二个 Pre-Norm（`post_attention_layernorm`）**：
   - 名字叫“post_attention（注意力之后）”，但它是**在 MLP 之前执行的归一化** ；
   - 刚刚 Attention 和残差相加之后，数值可能略有放大，在进入 MLP 前再做一次 RMSNorm 整理 。
2. **`self.mlp(...)`**：
   - 即前面学的 **SwiGLU**（双分支升维 2432 $\rightarrow$ SiLU 门控加权 $\rightarrow$ 降维回 768），进行深层的知识推理与模式记忆提取 。
3. **加回残差（`hidden_states + ...`）**：
   - 再次将 MLP 提炼出来的思考结论，叠加回主干特征上 。

### 收尾返回

```python
return hidden_states, present_kv
```

- `hidden_states`：这个 Block 彻底加工完毕后的输出特征，形状依然是规整的 `(B, L, 768)`，直接当作输入丢给第 2 个 Block 继续加工；
- `present_kv`：层层向上汇总，留存进最终的 KV Cache 字典里供自回归复用。

画出单个 Block 的数据流：

```
        ┌──────────────────────────────────┐
        │   x  ──▶ RMSNorm ──▶ Attention ──┼──▶ (+) ──▶ RMSNorm ──▶ FFN ──▶ (+)
        └──────────────────────────────────┘                        │
                 （残差：原始 x 直连过来相加）   （残差：FFN 输入直连相加）
```

**注意**：这里 norm 用的是 `config.hidden_size=768`（对整条向量归一化），而 Attention 里的 q_norm/k_norm 用 `head_dim=96`（对每个头归一化），是两个不同层级的 norm，别混淆。

---

## 9. MiniMindModel —— 主干网络

> 对应概念：embedding → 多层 block → 输出。

```python
def forward(self, input_ids, attention_mask, past_key_values, use_cache, **kwargs):
    start_pos = past_key_values[0][0].shape[1] if past_key_values[0] else 0  # 已缓存长度
    hidden_states = self.dropout(self.embed_tokens(input_ids))   # ① token id → 768 维
    # ② 取 RoPE 表里对应位置的那一段（start_pos 偏移 = KV Cache 的关键）
    position_embeddings = (self.freqs_cos[start_pos:start_pos+seq_len],
                           self.freqs_sin[start_pos:start_pos+seq_len])
    # ③ 逐层过 Block，收集每层的新 KV
    for layer, past_kv in zip(self.layers, past_key_values):
        hidden_states, present = layer(hidden_states, position_embeddings, past_kv, use_cache, attention_mask)
        presents.append(present)
    hidden_states = self.norm(hidden_states)   # ④ 最后一次归一化
    return hidden_states, presents, aux_loss
```

### 1. 计算已缓存长度：`start_pos`

```python
start_pos = past_key_values[0][0].shape[1] if past_key_values[0] else 0
```

- `past_key_values[0][0]` 取的是**第 0 层 Block 的 $K$ 缓存张量**，形状是 `(B, L_cached, heads, dim)` 。
- `.shape[1]` 就是取出此时显存里**已经存了多少个历史 token**（即已缓存长度） ；
- 如果这是刚开始输入的第一轮（Prompt 阶段），缓存为空，则 `start_pos = 0` 。

> 在代码 `start_pos = past_key_values[0][0].shape[1]` 中，被取形状的对象是**第 0 层 Block 的 Key 张量** 。
>
> 这个张量的完整形状是 **`(B, L, kv_heads, head_dim)`**，即一个 4 维张量 ：
>
> - **`.shape[0]` 是第 1 维（Index 0）**：代表 **`Batch Size`（批大小 $B$）**，即当前单次并行处理了几句话 。如果同时处理 2 个用户的请求，`shape[0]` 就是 2。
> - **`.shape[1]` 是第 2 维（Index 1）**：代表 **`Sequence Length`（序列长度 $L$）**，即当前显存里**已经积攒了多少个历史 token** 。
> - **`.shape[2]` 是第 3 维（Index 2）**：代表 `kv_heads`（KV 头数，MiniMind 中是 4） 。
> - **`.shape[3]` 是第 4 维（Index 3）**：代表 `head_dim`（每个头的维度，96）

### 2. 词嵌入与 Dropout

```python
hidden_states = self.dropout(self.embed_tokens(input_ids))  # (B, L) → (B, L, 768)
```

- 把输入的整数 ID 序列通过 `embed_tokens` 查表转换为 768 维稠密特征向量，并施加可选的 Dropout 防止过拟合。

### 3. RoPE 动态切片：`position_embeddings`

```python
position_embeddings = (self.freqs_cos[start_pos:start_pos+seq_len],
                       self.freqs_sin[start_pos:start_pos+seq_len])
```

- 模型在初始化时，就已经预先算好了一张超长的旋转三角函数大表 `self.freqs_cos`（长度通常支持到 32768） 。
- 这一步是**按当前输入的位置区间 `[start_pos, start_pos + seq_len]` 进行物理切片**，精准截取当前 token 对应的旋转角度 。

### 4. 遍历 8 个 Block 循环堆叠

```python
for layer, past_kv in zip(self.layers, past_key_values):
    hidden_states, present = layer(hidden_states, position_embeddings, past_kv, use_cache, attention_mask)
    presents.append(present)
```

- 通过 Python 的 `zip`，把第 $i$ 层 Block 和对应的第 $i$ 份历史缓存 `past_kv` 结对送入 ；
- 每一层算完后，主干特征 `hidden_states` 变得更加抽象深刻，并产出本层更新后的最新缓存 `present` ；
- 8 层全部跑完后，`presents` 列表里就收集齐了整整 8 层的最新记忆 。

### 5. 最终归一化与输出

```python
hidden_states = self.norm(hidden_states)  # ④ 最后一次归一化
return hidden_states, presents, aux_loss
```

- **`self.norm`**：这是经典的 **Final RMSNorm**。因为 Pre-Norm 结构下，各个 Block 的残差一直在直接累加，数值幅度随着层数堆叠逐渐变大 ；在出厂给分类头 `lm_head` 预测概率之前，必须做最后一次全局归一化，将特征重新约束回稳定尺度 。

### 模拟流程：

假设当前用户输入了 **`"我爱"`**，模型要生成后续的字。

### 阶段一：初次输入（Prefill 阶段）

用户第一次把完整的 Prompt 喂给模型 ：

- 输入文本：`["我", "爱"]`
- 分词器转化：`input_ids = [[101, 802]]`，此时批大小 $B=1$，序列长度 $L=2$。
- 历史缓存 `past_key_values = None`（因为是刚开局）。

#### 1. 计算时空起点 `start_pos`

- 检查发现历史缓存为空，所以 `start_pos = 0` 。
- 当前序列长度 `seq_len = 2`。

#### 2. 词嵌入（查表）

```python
hidden_states = self.dropout(self.embed_tokens(input_ids))
```

- 拿着 `[101, 802]` 去找形状为 `(6400, 768)` 的权重矩阵 ；
- 出来后的 `hidden_states` 形状变成了 **`(1, 2, 768)`**，变成了两个 768 维的静态词向量 。

#### 3. RoPE 动态切片（领时钟指针）

```python
position_embeddings = (self.freqs_cos[0 : 2], self.freqs_sin[0 : 2])
```

- 从 32K 的大表里，把**第 0 行（位置 0，给“我”）**和**第 1 行（位置 1，给“爱”）**的旋转角度切片出来 。

#### 4. 穿过 8 个 Block（8 道工序提炼）

代码进入 `for layer, past_kv in zip(self.layers, past_key_values):` 循环 ：

- **Block 0**：

  - 拿着位置 0 和 1 的角度旋转 Q 和 K；
  - “爱”和“我”进行自注意力沟通，生成该层专属的 $K_0, V_0$；
  - 走 SwiGLU 提炼，输出特征；
  - 将本层的 $(K_0, V_0)$ 塞进 `presents` 列表 。

- **Block 1 到 Block 7**：

  - 一层接着一层深化语义，每层都把自己的记忆存进 `presents` 。

- **8 层全部穿完后**：

  - `hidden_states` 形状依然是 `(1, 2, 768)`，但此时第 2 个位置的向量已经充满深层语义；

  > 第二个位置（位置 1：“爱”）看到了什么？
  >
  > - 它位于序列的末尾，**前面所有的历史它都能光明正大地看** ；
  > - 它的自注意力权重可以分配给位置 0（“我”）和位置 1（“爱”） ；
  > - 它的 768 维向量里**同时打包了“我”的情报和“爱”的情报** ！

  - `presents` 列表里装齐了整整 8 层的历史缓存：`[(K0, V0), (K1, V1), ..., (K7, V7)]`，每个张量的形状都是 `(1, 2, 4, 96)` 。

  > 形状公式=(B, L, kv_heads, head_dim)=(1, 2, 4, 96)

#### 5. 最终归一化出厂

```python
hidden_states = self.norm(hidden_states)
```

- 做最后的 Final RMSNorm，把累计变大的数值重新约束在稳定区间 。
- `MiniMindModel` 将 `hidden_states` 和 `presents` 一并返回出去。

### 阶段二：外层预测出第一个新字

在 `MiniMindModel` 外面，分类头 `lm_head` 拿着最后一个位置的特征 `hidden_states[:, -1, :]` 乘以词表矩阵，算出了下一个字是 **`"写"`**（ID: `305`） 。

### 阶段三：极速自回归生成（Decode 阶段）

现在要预测再下一个字了，模型再次调用 `MiniMindModel.forward()`，但这次有了质的变化 ！

- **输入输入**：只输入刚才吐出的**单个字** `input_ids = [[305]]`（“写”），长度变成了 **$L = 1$** ！
- **历史缓存**：把上一轮存下的包含 8 层记忆的 `presents` 喂给形参 `past_key_values` 。

再次走一遍主干流程：

#### 1. 重新计算时空起点 `start_pos`

```python
start_pos = past_key_values[0][0].shape[1]  # 取出上轮缓存的长度，等于 2
```

- 代码敏锐地发现：前面已经积攒了 2 个历史字了，所以新字“写”的绝对位置起点是 **`start_pos = 2`** ！

#### 2. 词嵌入

- 单字“写”查表，得到 `hidden_states`，形状是 **`(1, 1, 768)`** 。

#### 3. RoPE 动态切片（绝不认错位置）

```python
position_embeddings = (self.freqs_cos[2 : 3], self.freqs_sin[2 : 3])
```

- 切片范围是 `[2 : 2 + 1]`，**精准截取第 2 行的角度参数** 。
- 单字“写”虽然现在是单独输入的，但模型给它带上的“时钟指针”是属于时空第 3 棒（索引 2）的角度 ！

#### 4. 穿过 8 个 Block（拼接记忆）

再次循环 8 个 Block ：

- **Block 0**：
  - 算出的新字“写”的 $K_{写}, V_{写}$ 只有 1 个长度；
  - 敏捷地通过 `torch.cat` 把上一轮的 `(K_我, K_爱)` 和新的 `K_写` 拼成长度为 3 的大账本；
  - “写”的查询向量 $Q_{写}$ 同时去比对这 3 个字，吸收了“我爱”的语义；
  - 更新后的 3 长度账本存入本轮的 `presents` 。
- **Block 1 到 Block 7**：
  - 8 个层各自拼接自己的记忆，算力开销极低（只算 1 个字） 。

#### 5. 最终出厂

- Final RMSNorm 归一化，再次输出 `hidden_states`（长为 1）和扩展到长度为 3 的 `presents` 。
- 外层 `lm_head` 顺利预测出下一个字是 **“代”**。

---

## 10. MiniMindForCausalLM —— 顶层 + generate

> 对应概念：从 logits 到 loss（训练）与逐 token 解码（推理）。

### 10.1 训练路径（forward + loss）

```python
def forward(self, input_ids, ..., labels=None, **kwargs):
    hidden_states, past_kv, aux_loss = self.model(...)
    logits = self.lm_head(hidden_states)     # (B, L, 768) → (B, L, 6400)
    if labels is not None:
        x, y = logits[..., :-1, :], labels[..., 1:]   # 关键：错位一位！
        loss = F.cross_entropy(x.reshape(-1, 6400), y.reshape(-1), ignore_index=-100)
    return ...
```

在训练阶段，模型是一口气把整句话吃进去的 ：

```python
if labels is not None:
    # 核心：错开一位！
    x = logits[..., :-1, :]   # 去掉最后一个位置的预测
    y = labels[..., 1:]       # 去掉第一个位置的真实标签
    loss = F.cross_entropy(x.reshape(-1, 6400), y.reshape(-1), ignore_index=-100)
```

**为什么必须错开一位？（错位对齐）**

假设我们拿训练集里的 `"我 爱 写 代 码"` 来教模型，这句话总长 $L=5$ ：

| 序列位置 $i$ | 看到的输入上下文         | 此时模型输出的 `logits[i]` 在预测谁？ | 对应的真实答案应该找谁？ |
| :----------- | :----------------------- | :------------------------------------ | :----------------------- |
| **位置 0**   | 看到：`"我"`             | 预测**位置 1**                        | **`labels[1]`（"爱"）**  |
| **位置 1**   | 看到：`"我 爱"`          | 预测**位置 2**                        | **`labels[2]`（"写"）**  |
| **位置 2**   | 看到：`"我 爱 写"`       | 预测**位置 3**                        | **`labels[3]`（"代"）**  |
| **位置 3**   | 看到：`"我 爱 写 代"`    | 预测**位置 4**                        | **`labels[4]`（"码"）**  |
| **位置 4**   | 看到：`"我 爱 写 代 码"` | 预测**位置 5**（后面没字了）          | 无意义，不参与算分       |

可以清楚看到：

- **预测方 $x$**：只需要拿 **前 4 个位置** 的预测（`logits[..., :-1, :]`） ；
- **真实答案 $y$**：必须从 **第 2 个字开始对齐**（`labels[..., 1:]`） ；

### 10.2 推理路径（generate 解码循环）

```python
for _ in range(max_new_tokens):
    # 1. 单步前向传播
    outputs = self.forward(input_ids[:, past_len:], ..., use_cache=True)
    
    # 2. 提取打分并调温
    logits = outputs.logits[:, -1, :] / temperature
    
    # 3. 采样出新词
    next_token = multinomial(softmax(logits))
    
    # 4. 拼接序列与退出判断
    input_ids = cat([input_ids, next_token])
    if next_token == eos_token_id:
        break
```

推理时没有标准答案，模型必须自力更生，**把上一秒自己吐出来的词拼到句尾，当成下一秒的输入** 。

**7 步生成接力赛拆解**

1. **`forward(..., use_cache=True)`**：
   借助 KV Cache，只把最新吐出来的这 1 个词喂进去计算，毫秒级得出该词的隐藏状态 。
2. **`outputs.logits[:, -1, :] / temperature`**：
   - 提取最新出炉的 6400 个候选词得分（Logits） ；
   - **除以 `temperature`（温度）**：温度越低（如 0.2），得分最高的词会被无限放大，模型越严肃保守；温度越高（如 1.2），得分分布越平缓，模型想象力越丰富。
3. **重复惩罚（Repetition Penalty）**：
   检查前文已经出现过的词，把它们对应的 Logit 打分强行扣减，防止模型像卡带的复读机一样死循环说胡话。
4. **Top-K 截断**：
   只保留打分最高的前 $K$ 个词（比如前 50 名），剩下的全部改成 $-\infty$（概率清零），防范冷门生僻词捣乱。
5. **Top-P 截断（核采样）**：
   把概率从大到小累加，只保留累计概率达到 $P$（如 0.9）的核心头部候选词，截断长尾杂质。
6. **`multinomial(softmax(logits))`**：
   将最终平整后的打分通过 Softmax 变成概率轮盘，按概率随机投骰子选出一个 token ID（新字）。
7. **`cat` 拼接与 `eos` 终止**：
   把选出的新字拼到已生成的文章末尾；如果摇出来的字恰好是结束符 `<eos>`（End Of Sequence），或者达到了最大长度限制，循环直接 `break` 终止，生成完毕。

---

## 11. 终极检验：不看代码画出完整数据流

```
input_ids  (1, L)                              [int，token 编号]
   │  embed_tokens 查表
   ▼
(1, L, 768)                                     [float，每个 token 一个 768 维向量]
   │  重复 8 次 MiniMindBlock：
   │     RMSNorm → Attention(→ QKV 投影、QK-Norm、RoPE、因果 mask / KV Cache、GQA 复制)
   │              → 残差相加
   │     RMSNorm → FFN(SwiGLU) → 残差相加
   ▼
(1, L, 768)
   │  final RMSNorm
   ▼
(1, L, 768)
   │  lm_head（与 embed_tokens 共享权重）
   ▼
logits (1, L, 6400)                             [每个位置 = 下一个 token 的 6400 个分数]
   │
   ├─ 训练：logits[:-1] vs labels[1:] 算交叉熵
   └─ 推理：取最后一个位置 → temperature/top-k/top-p → 采样 → 接回 → 循环
```

### 阶段一：词嵌入查表 (Embedding)

- **输入**：`input_ids`，形状为 `(1, L)`，内部全为离散正整数（如 `[101, 802]`） 。
- **处理组件**：`embed_tokens` 权重矩阵 `(6400, 768)` 。
- **输出变化**：
  - **形状**：扩展为 **`(1, L, 768)`** ；
  - **数值**：从“整数索引”变成了“连续稠密浮点数” ；
  - **语义状态**：字典的静态表征。每个词拥有了 768 个初始特征，但此时**互不相识，完全不知道上下文关系** 。

### 阶段二：单层 MiniMindBlock 内部微观变化（循环 8 次）

在每个 Block 中，张量始终保持 `(1, L, 768)` 的主干骨架，但内部数据经历了复杂的拆解、重构与融合 ：

```
text主干 (1, L, 768) ─────┬──▶ [ RMSNorm 1 ] ──▶ [ Attention ] ──▶ (＋) ─────┬──▶ [ RMSNorm 2 ] ──▶ [ SwiGLU ] ──▶ (＋) ──▶ 输出
                     │                                         ▲         │                                     ▲
                     └──────────────── 残差旁路 ────────────────┘         └─────────────── 残差旁路 ────────────┘
```

#### 1. Pre-Norm 1（入关安检）

- **形状**：保持 `(1, L, 768)` 
- **数值变化**：沿着最后一个 768 维求均方根并缩放，数值波动被严格拉平在 1.0 上下 。
- **语义状态**：脱去上一层累加带来的异常大数值，为 Attention 准备好平稳纯净的输入 。

#### 2. Attention 机制内部的七十二变

- **QKV 投影与分头**：
  - 线性映射并切分成多头：$Q$ 变为 `(1, L, 8, 96)`；$K$ 和 $V$ 变为 `(1, L, 4, 96)`（GQA 结构） 。
  - 物理意义：由整体特征切分为并行的局部视角 。
- **QK-Norm**：
  - 分别对 $Q$ 和 $K$ 的每个头的 96 维做独立 RMSNorm，把数值死死按在单位尺度，**防止点积乘法后分数爆炸** 。
- **RoPE（旋转位置编码）**：
  - 形状不变。利用当前时空位置的角度 $\theta$，在 48 对二维平面上旋转 $Q$ 和 $K$ 的向量方向 。
  - 物理意义：**为静态向量烙印上时间戳**，点积时自动获得“相隔多远”的相对距离感知 。
- **因果 mask / KV Cache 介入**：
  - 若为训练：因果 mask 构造上三角 $-\infty$ 矩阵，遮挡未来答案，强制单向因果 ；
  - 若为推理：读取前文缓存好的历史 $K, V$，将新的 $K, V$ 沿序列轴拼进去，形状扩展为 `(1, L_total, 4, 96)` 。
- **GQA 对齐与点积加权**：
  - `repeat_kv`：将 4 个 KV 头展开对齐为 8 个头（`(1, L, 8, 96)`）；
  - 点积打分：$Q \cdot K^T / \sqrt{96} \rightarrow \text{Softmax}$，算出每个词对历史所有词的依赖比例 
  - 乘 $V$ 加权融合：抓取历史信息，重新合并多头投影回 **`(1, L, 768)`** 。
  - 语义状态：输出了当前词收集到的**全句上下文增量特征** 。

#### 3. 第一次残差相加（主干汇合）

- **计算**：$\text{主干原始 } x + \text{Attention增量}$ 。
- **语义状态**：词向量完成了第一阶段升级，**既保留了自身原本的属性，又融入了上下文环境** 。

#### 4. Pre-Norm 2

- **形状**：保持 `(1, L, 768)` 。
- **数值变化**：再次对相加后的特征做 RMSNorm，抚平加法带来的方差放大 。

#### 5. FFN (SwiGLU) 知识提炼

- **升维展开**：`gate_proj` 和 `up_proj` 并行将 768 维映射为 2432 维 ；
- **门控过滤**：$\text{SiLU}(\text{gate}) \odot \text{up}$，门控分支决定对哪些概念放行放大、对哪些静音抑制 ；
- **降维压缩**：`down_proj` 将过滤后的特征打包压回 **`(1, L, 768)`** 。
- **语义状态**：模型调用自身储存的海量常识，对刚搜集到的上下文进行了深度的**模式识别与逻辑消化** 。

#### 6. 第二次残差相加

- **计算**：$\text{主干 } x + \text{FFN消化结论}$ 。
- **语义状态**：当前 Block 彻底加工完毕。重复这套工序 8 次后，张量中的数值完成了从“词面感知”到“逻辑意图”的质变飞跃 。

### 阶段三：出厂整理与分类头投影

- **Final RMSNorm**：
  - 形状不变，依然是 `(1, L, 768)` ；
  - 数值被最后整理规范，消除 8 层连续相加积累的能量膨胀 。
- **lm_head 线性投影**：
  - 形状从 **`(1, L, 768)`** 扩展为 **`(1, L, 6400)`**；
  - 权重矩阵本质上是 `embed_tokens` 的转置（共享权重）；
  - **数值变化**：由隐藏特征变成了 6400 个浮点数得分（Logits） ；
  - **物理语义**：序列中每个位置，都对词表里的全部 6400 个词给出了“紧接着我出现的意愿分” 。

### 阶段四：下游分支的最终归宿

#### 训练分支（反向传播更新参数）

- **错位截取**：
  - 取 `logits[:, :-1, :]`，形状为 `(1, L-1, 6400)`（前 $L-1$ 个位置的预测） ；
  - 取 `labels[:, 1:]`，形状为 `(1, L-1)`（后 $L-1$ 个真实发生的下一个词） 。
- **交叉熵计算**：
  - 展平成二维后送进 `F.cross_entropy`，算出单一标量损失值 `Loss` ；
  - 数据流向终点，触发 `loss.backward()`，梯度沿着加法主干逆流而上，全量更新模型权重 。

#### 推理分支（逐字采样生成新文本）

- **只取末尾**：截取 `logits[:, -1, :]`，形状变成一维数组 **`(1, 6400)`**（只看最新刚读完全文的位置） ；
- **缩放与筛选**：除以 `temperature` 调整平缓度，经过 Top-K/Top-P 截断把低分冷门词抹成 $-\infty$；
- **概率转化**：`Softmax` 将得分转为总和等于 1 的概率分布；
- **离散采样**：`torch.multinomial` 摇骰子，从 6400 个候选中选出 **1 个整数 ID**（新词） ；
- **循环闭环**：新词拼接到原序列后面，作为下一轮输入，周而复始。

---

## 12. 动手练习（比纯读更有效）

**打印模型结构**：`python -c "from model.model_minimind import MiniMindForCausalLM; print(MiniMindForCausalLM())"`，对照源码看每一层是不是和你理解的对应。

```python

(minimind) D:\project\Myminimind>python -c "from model.model_minimind import MiniMindForCausalLM; print(MiniMindForCausalLM())"
MiniMindForCausalLM(
  (model): MiniMindModel(
    (embed_tokens): Embedding(6400, 768)
    (dropout): Dropout(p=0.0, inplace=False)
    (layers): ModuleList(
      (0-7): 8 x MiniMindBlock(
        (self_attn): Attention(
          (q_proj): Linear(in_features=768, out_features=768, bias=False)
          (k_proj): Linear(in_features=768, out_features=384, bias=False)
          (v_proj): Linear(in_features=768, out_features=384, bias=False)
          (o_proj): Linear(in_features=768, out_features=768, bias=False)
          (q_norm): RMSNorm()
          (k_norm): RMSNorm()
          (attn_dropout): Dropout(p=0.0, inplace=False)
          (resid_dropout): Dropout(p=0.0, inplace=False)
        )
        (input_layernorm): RMSNorm()
        (post_attention_layernorm): RMSNorm()
        (mlp): FeedForward(
          (gate_proj): Linear(in_features=768, out_features=2432, bias=False)
          (down_proj): Linear(in_features=2432, out_features=768, bias=False)
          (up_proj): Linear(in_features=768, out_features=2432, bias=False)
          (act_fn): SiLUActivation()
        )
      )
    )
    (norm): RMSNorm()
  )
  (lm_head): Linear(in_features=768, out_features=6400, bias=False)
)

(minimind) D:\project\Myminimind>
```

**验证 GQA 形状**：手写一段，模拟 `q_proj` 输出 (1, 8, 8, 96) → 过 `repeat_kv` 后是否变成 (1, 8, 8, 96)，直观感受「复制不占额外数据」。

```python
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
  """输入 x: (B, L, num_kv_heads, head_dim)"""
  if n_rep == 1:
    return x
  B, L, num_kv_heads, head_dim = x.shape
  # 核心三步：插维 (None) -> 视图扩展 (expand) -> 展平重塑 (reshape)
  return (
      x[:, :, :, None, :]
      .expand(B, L, num_kv_heads, n_rep, head_dim)
      .reshape(B, L, num_kv_heads * n_rep, head_dim)
  )
```

```python
=============================================
q 形状              : torch.Size([1, 8, 8, 96])
k 原始形状           : torch.Size([1, 8, 4, 96])
k 经过 repeat_kv 形状: torch.Size([1, 8, 8, 96])
是否完全对齐        : True
=============================================
k 原始张量内存首地址 : 140239420088320
k_view 视图内存首地址: 140239420088320
是否共享同一块物理内存: True (实锤零数据拷贝！)
k_view 各维度步长    : (3072, 384, 96, 0, 1)
```

**验证因果 mask**：`torch.full((5,5), -inf).triu(1)` 打印出来看长什么样，理解「位置 i 只看 0..i」。

```
tensor([
    [0., -inf, -inf, -inf, -inf],
    [0., 0., -inf, -inf, -inf],
    [0., 0., 0., -inf, -inf],
    [0., 0., 0., 0., -inf],
    [0., 0., 0., 0., 0.],
])
```

**改超参看变化**：把 `MiniMindConfig(num_hidden_layers=2)` 或 `hidden_size=256` 建一个新 config，打印参数总量，感受「改 config = 改模型规模」。

```python
(minimind) D:\project\Myminimind>python myfile\MiniMindConfig.py
========================= 1. MiniMind-3 默认基准配置 =========================
层数 (layers): 8 | 隐藏维度 (hidden): 768 | FFN中间维: 2432
总参数量       : 63,912,192 (63.91 M)
BF16 权重显存  : 121.90 MB

========================= 2. 浅层版 (层数 8 -> 2) =========================
层数 (layers): 2 | 隐藏维度 (hidden): 768 | FFN中间维: 2432
总参数量       : 19,665,024 (19.67 M)
BF16 权重显存  : 37.51 MB

========================= 3. 瘦身版 (维度 768 -> 256) =========================
层数 (layers): 8 | 隐藏维度 (hidden): 256 | FFN中间维: 832
总参数量       : 8,328,448 (8.33 M)
BF16 权重显存  : 15.89 MB
```

**验证错位 loss**：随便造一组 `input_ids` 和 `labels`（labels = input_ids 右移一位），喂进 forward，确认 loss 能算出来，理解 `:-1` 与 `1:` 的对应关系。

```python
(minimind) D:\project\Myminimind>python myfile\verify_loss.py   
============================================================
原始 input_ids 形状: torch.Size([1, 5]) | 内容: [[101, 205, 308, 412, 520]]
原始 labels    形状: torch.Size([1, 5])    | 内容: [[101, 205, 308, 412, 520]]
============================================================
【模型内置计算】Loss 值: 9.0295

==================== 手动错位对齐映射展示 ====================
第 1 题: 看完前文 [101] (对应 logits[0, 0, :]) ──▶ 预测的目标是: 205
第 2 题: 看完前文 [101, 205] (对应 logits[0, 1, :]) ──▶ 预测的目标是: 308
第 3 题: 看完前文 [101, 205, 308] (对应 logits[0, 2, :]) ──▶ 预测的目标是: 412
第 4 题: 看完前文 [101, 205, 308, 412] (对应 logits[0, 3, :]) ──▶ 预测的目标是: 520
============================================================
【手动切片计算】Loss 值: 9.0295
两者是否完全一致: True
```

切片的数学原理如下，长度为 5 的序列最终产出 **4 道考题** ：

```python
原始序列:     [ 我(101) ,  爱(205) ,  写(308) ,  代(412) ,  码(520) ]
              ───────────────────────────────────────────────────
logits[:-1]:  [ 预测位置1, 预测位置2, 预测位置3, 预测位置4 ]  <-- 共 4 个预测
                     │          │          │          │
                     ▼          ▼          ▼          ▼
labels[1:]:   [  爱(205) ,  写(308) ,  代(412) ,  码(520) ]  <-- 共 4 个标准答案
```

- **`logits[:-1]` 去掉末尾**：位置 4（“码”）预测的是第 6 个字，但当前文本只有 5 个字，根本没有第 6 个字作为标准答案，所以把它剔除 ；[github](https://github.com/huggingface/transformers/issues/32944)
- **`labels[1:]` 去掉开头**：位置 0（“我”）是作为已知的开端引子被输入进来的，前面没有任何词预测它，所以不需要把它当作被预测的目标 ；[github](https://github.com/huggingface/transformers/issues/32944)
- 两者错开一位后，长度完全匹配（都是 4），一一对齐计算交叉熵惩罚项，模型便学会了因果顺推逻辑 。

● 面试官
  ---

  ### **A. 整体画面（数据流）**
  Q1（概念题）一句话说清：MiniMindForCausalLM 从输入到输出，内部经过哪三段变换？每一段的输入输出形状分别是什么？

input_id [B,L]--->  embedding [B,L,vocabsize] --> 自注意力+FFN层 [B,L,vocabsize] 

  Q2（概念题）input_ids 的形状是 (B, L)，logits 的形状是 (B, L, vocab_size)。请问：logits[0, 2, :] 这 6400 个数字，物理意义上代表什么？

词表对应的概率 X

  Q3（判断题）有人说：logits[0, -1, :] 是「模型预测出的最后一个 token 是什么」。这句话对吗？如果不对，准确的说法是什么？

不对，预测的应该是各个token的概率 X 也不是概率，是得分

###  **B. MiniMindConfig（超参）**

  Q4（计算题）hidden_size=768、num_attention_heads=8，那么 head_dim 是多少？这个 head_dim 在哪些地方被用到？

768 / 8 ，注意力头会用到

  Q5（概念题）num_attention_heads=8，但 num_key_value_heads=4。这说明模型用了什么注意力机制？为什么这么做能「省显存」？

group 机制  KV cache

  Q6（计算题）intermediate_size=2432 是怎么算出来的？为什么作者不干脆取一个整数（比如 2500）？

FFN 中间层 ≈ 3.2 倍 hidden_size，经验值，对齐硬件

  Q7（概念题）tie_word_embeddings=true 是什么意思？如果设为 false，会多出多少参数（minimind-3 的规模下）？

就是xx和xx保持一样的参数，多出一倍

  Q8（概念题）rope_theta=1e6 相比早期 LLaMA 的 10000，改大之后有什么用？（提示：和「支持长文本」有关，但要说清为什么）

改大之后，旋转位置动的更少？

  Q9（估算题）minimind-3 号称约 64M 参数，请口述一下这个数大致是怎么拆出来的（embedding + 每层 attention + 每层 FFN），不需要精确到个位。



---

  👇 先停在这里，自己答完再往下看答案。

---

参考答案

  Q1

  ┌─────┬──────────────────────┬───────────────────────────────────────────────────────┐
  │ 段  │         模块         │                    输入 → 输出形状                    │
  ├─────┼──────────────────────┼───────────────────────────────────────────────────────┤
  │ 1   │ embed_tokens（查表） │ (B, L) → (B, L, 768)                                  │
  ├─────┼──────────────────────┼───────────────────────────────────────────────────────┤
  │ 2   │ 8 个 MiniMindBlock   │ (B, L, 768) → (B, L, 768)（形状不变，内容被反复提炼） │
  ├─────┼──────────────────────┼───────────────────────────────────────────────────────┤
  │ 3   │ lm_head（投影）      │ (B, L, 768) → (B, L, 6400)                            │
  └─────┴──────────────────────┴───────────────────────────────────────────────────────┘

768：隐藏层维度（hidden_size / d_model）

6400：词表大小（vocab_size）

Q2

代表**「句子 1 的第 3 个位置」上，对词表里每一个 token（共 6400 个）紧跟在它后面出现的倾向得分**。

关键点：位置 i 的 logits 是「看到第 i 个 token 后，预测第 i+1 个 token」的投票，不是「第 i 个 token 是什么」。第 3 个位置（索引 2）的 logits 预测的是第 4 个位置。 

  Q3

不对（这是最经典的陷阱）。

logits[0, -1, :] 是「看完最后一个 token 之后，下一个 token 是什么」的 6400 个分数。要拿到真正的下一个 token，还得对这一个分数向量做 softmax/argmax 或采样，选出一个 token id 来。

 Q4

  head_dim = hidden_size / num_attention_heads = 768 / 8 = 96。

  用在哪：

① Attention 里 q/k/v 投影输出按 (heads, head_dim) reshape，每个头在 96 维子空间做点积；

② q_proj 输出维度 = 8 × 96 = 768；

③ QK-Norm 是对每个头的 96 维做归一化；

④ RoPE 的维度也是 head_dim。

 Q5

  GQA（分组查询注意力）：8 个 q 头，但只有 4 组 KV，n_rep = 8/4 = 2，每 2 个 q 共享 1 组 KV。

  省显存的原因在推理的 KV Cache：KV Cache 要缓存每一层每个 KV 头的 K 和 V，kv 头从 8 砍到 4，cache 直接省一半。同时 k_proj/v_proj 矩阵也变小（768×384 而非 768×768）。

 Q6

  intermediate_size = ceil(768 × π / 64) × 64 = ceil(37.699...) × 64 = 38 × 64 = 2432。

  不取 2500 是因为：

① 这是 Qwen 系「深而窄」的 Scaling 经验值（FFN ≈ 3.2 倍 hidden_size）；

② 对齐到 64 的倍数，方便 GPU 张量核心（Tensor Core）对齐加速。记住「≈3.2倍」即可，公式本身不必背。

Q7

 tie_word_embeddings=true 表示输入embedding矩阵 embed_tokens.weight 和输出层 lm_head.weight 共用同一块物理权重（输出时转置使用）。

 若 false：embed_tokens 需要 6400×768 ≈ 4.9M 参数，lm_head 需要 768×6400 ≈ 4.9M 参数，会多出约 4.9M（相当于一个 embedding 的量），所以共享能省约 490 万参数。

Q8

  rope_theta 是 RoPE 的**基础角频率基数**。它决定不同维度的频率衰减速度：**theta 越大 → 波长越长 → 低频维度震荡越慢。**

  Q9

  拆法（约数即可）：

  - embed_tokens：6400 × 768 ≈ 4.9M
  - 每层 Attention：q_proj 768×768 + k_proj 768×384 + v_proj 768×384 + o_proj 768×768 ≈ 1.77M
  - 每层 FFN（SwiGLU 三块）：3 × 768×2432 ≈ 5.6M
  - 每层 ≈ 7.37M，8 层 ≈ 58.9M
  - 总计 ≈ 4.9M + 58.9M ≈ 63.8M ≈ 64M ✓

  （正好是 GPT-3 175B 的约 1/2700）

---

### **C. RMSNorm（Pre-Norm 归一化）**

  Q10（公式题）写出 RMSNorm 的公式，和 LayerNorm 逐项对比：哪一步被砍掉了？

不用减去均值  还有平移

  Q11（概念题）RMSNorm 敢砍掉「减均值、平移」还几乎不掉点，依据是什么？换来了什么收益？

论文，实验得到的，节省计算开销；少了一个平移参数

  Q12（概念题）什么是 Pre-Norm？和原始 Transformer 的 Post-Norm 有什么区别，为什么现代 LLM 几乎都用 Pre-Norm？

就是在注意力层+FFN之前做归一化，这样更稳定

  Q13（代码题）forward 里的 `x.float()` 和最后的 `.type_as(x)` 分别在防什么？（提示：半精度训练）

不懂，应该和训练精度有关；半精度（BF16/FP16）下算平方、开方易溢出或精度不够，先转 FP32 再算更稳。然后转回去

---

### **D. RoPE（旋转位置编码）** ⭐ 重点难点

  Q14（概念题）Attention 是 `q·k` 点积，为什么说它「对 token 顺序完全无感知」？举个「不注入位置会出问题」的例子。

🐶追我，我追🐶； 没有位置编码的概念

  Q15（概念题）RoPE 的核心思想是什么？和「绝对位置编码（位置向量直接加到 embedding）」的根本区别在哪？

引入相对位置，旋转编码  把 q、k 在二维平面里**旋转一个角度**，角度与位置 m 成正比

  Q16（性质题）RoPE 最神奇的性质：旋转后的 $q_m\cdot k_n$ 只依赖相对位置 $(m-n)$。这意味着它编码的是哪种位置信息？为什么这正好是注意力想要的？

相对位置信息，词语与词语之间的相对信息

  Q17（代码题）`freqs = 1.0 / (rope_base ** (arange/dim))` 和 `torch.outer(t, freqs)` 分别在算什么？

第一个是算不同频率，方便后面分配； 分配不同位置的频率

  `freqs` 算每个维度对的旋转频率：第 i 个维度对频率 $=1/(\theta^{2i/dim})$，即「每走一个位置旋转多少角度」，i 越大频率越低、转得越慢。

`torch.outer(t, freqs)` 是外积，把位置 t（0~end-1）与每个维度对频率两两相乘，得到 `(end, dim//2)` 的表，每格 = **位置 t 在维度 i 的旋转角度。**

  Q18（代码题）`rotate_half` 为什么是「前后两半交换、前半取负」？它和旋转公式是什么关系？

  把相邻两维看成复数的实部/虚部 `(a+bi)`，旋转 = 复数乘法 `(a+bi)(cosθ+i·sinθ)`，展开后实部 `=a·cosθ−b·sinθ`、虚部 `=a·sinθ+b·cosθ`。`rotate_half` 把 `(a,b)` 变成 `(−b,a)`，用来构造「乘 sin 的那一半」，于是 `x*cos + rotate_half(x)*sin` 正好就是旋转公式。

  Q19（概念题）什么是 YaRN 外推？它的核心 trick 是什么（提示：高频压缩、低频不动）？

 YaRN 是 RoPE 的长度外推 trick：外推时把**高频维度压缩**（除以 factor）、**低频维度不动**。这样短距离位置（高频主导）保持不变，长距离位置（低频主导）也能被区分。代码里的 `ramp` 是线性过渡带，让压缩只作用于高频部分。初学不要求手推，知道「RoPE 天生适合外推 + YaRN 进一步优化」即可。

---

### **E. GQA（分组查询注意力）—— repeat_kv**

  Q20（概念题）MHA / MQA / GQA 的区别是什么？minimind-3 用哪种，`n_rep` 是多少？

8 8/ 81 / 84 ，last,

  minimind-3：`num_attention_heads=8、num_key_value_heads=4`，`n_rep = 8/4 = 2`。

  Q21（概念题）GQA 为什么能「省显存」？关键在推理阶段的哪个结构？k/v 投影矩阵也因此省了多少？

KVcache, 

 k_proj/v_proj 矩阵从 768×768 降到 768×384，各省约一半参数（约 295K）。

  Q22（代码题）`repeat_kv` 里的 `expand` 为什么不真复制数据、几乎零开销？它和 `repeat` 的区别是什么？

  `expand` 返回共享内存的**视图**——不分配新内存、不复制数据，只把 shape 标记成新的（某维标记为可广播），访问 `[..,0,..]` 和 `[..,1,..]` 指向同一块内存。`repeat`/`tile` 才真正复制 n 份、分配 n 倍内存。所以 GQA 的「复制对齐」几乎零开销。

---
  👇 先停在这里，自己答完再往下看答案。

---

参考答案

  Q10

$$
  \text{RMSNorm}(x) = \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}} \odot \text{weight}
$$

  逐项对比：$\text{LayerNorm}(x)=\dfrac{x-\mu}{\sqrt{\sigma^2+\epsilon}}\odot\gamma+\beta$。

  被砍掉的是**减均值（去中心化 $\mu$）**和**平移（$\beta$）**两步，只保留「除以均方根 + 可学习缩放 $\gamma$」。

  Q11

  实验证明「减均值」对网络稳定性的贡献几乎可忽略，真正起作用的是「缩放」（把数值尺度压到稳定范围）。砍掉后省下减均值这次全局归约，计算更快（论文称快约 10%～50%），且不需要 bias 参数 $\beta$。

  Q12

  - **Post-Norm**（原始 Transformer）：先 `x + Sublayer(x)` 再归一化，归一化在残差之后，梯度回传要穿过 norm，深层易爆炸/消失，训练不稳、要小学习率 + 大量 warmup。
  - **Pre-Norm**（GPT-2 起）：先 `Norm(x)` 再进子层，最后残差相加 `x + Sublayer(Norm(x))`。残差「抄近路」干净直通，梯度无损回传，深层也好训。现代 LLM 几乎全用 Pre-Norm。

  Q13

  - `x.float()`：半精度（BF16/FP16）下算平方、开方易溢出或精度不够，先转 FP32 再算更稳。
  - `.type_as(x)`：算完转回输入原 dtype（如 BF16），保持整条链路 dtype 一致。

  Q14

  内积只衡量两个向量的「方向相似度」，没有任何一项知道 token 各自在第几个位置，所以分数和顺序无关。例：抹掉位置后「猫追狗」和「狗追猫」的注意力分数一模一样，分不清谁追谁。

  Q15

  RoPE 不把位置「加」到向量上，而是把 q、k 在二维平面里**旋转一个角度**，角度与位置 m 成正比。绝对编码的位置是绝对值，外推差；RoPE 通过旋转把位置编码成相对关系，天然支持外推。

  Q16

  编码的是**相对位置**——第 m 个和第 n 个词「距离多远」。注意力分数本就该由两个词的相对远近决定，而不是「绝对位置 m」这种无迁移意义的量，所以 RoPE 正好把注意力想要的东西直接写进点积，且对任意长度都定义良好。

  Q17

  `freqs` 算每个维度对的旋转频率：第 i 个维度对频率 $=1/(\theta^{2i/dim})$，即「每走一个位置旋转多少角度」，i 越大频率越低、转得越慢。`torch.outer(t, freqs)` 是外积，把位置 t（0~end-1）与每个维度对频率两两相乘，得到 `(end, dim//2)` 的表，每格 = 位置 t 在维度 i 的旋转角度。

  Q18

  把相邻两维看成复数的实部/虚部 `(a+bi)`，旋转 = 复数乘法 `(a+bi)(cosθ+i·sinθ)`，展开后实部 `=a·cosθ−b·sinθ`、虚部 `=a·sinθ+b·cosθ`。`rotate_half` 把 `(a,b)` 变成 `(−b,a)`，用来构造「乘 sin 的那一半」，于是 `x*cos + rotate_half(x)*sin` 正好就是旋转公式。

  Q19

  YaRN 是 RoPE 的长度外推 trick：外推时把**高频维度压缩**（除以 factor）、**低频维度不动**。这样短距离位置（高频主导）保持不变，长距离位置（低频主导）也能被区分。代码里的 `ramp` 是线性过渡带，让压缩只作用于高频部分。初学不要求手推，知道「RoPE 天生适合外推 + YaRN 进一步优化」即可。

  Q20

  | 类型 | q 头 | kv 头 | 说明 |
  |---|---|---|---|
  | MHA（多头） | 8 | 8 | 每对 q 有自己的 kv |
  | MQA（多查询） | 8 | 1 | 所有 q 共享 1 组 kv，最省但质量略降 |
  | **GQA（分组）** | 8 | 4 | 每 2 个 q 共享 1 组 kv ✅ 本项目 |

  minimind-3：`num_attention_heads=8、num_key_value_heads=4`，`n_rep = 8/4 = 2`。

  Q21

  关键在推理的 **KV Cache**：它要缓存每层每个 kv 头的 K 和 V，kv 头从 8 砍到 4，cache 直接**省一半**。同时 k_proj/v_proj 矩阵从 768×768 降到 768×384，各省约一半参数（约 295K）。

  Q22

  `expand` 返回共享内存的视图——不分配新内存、不复制数据，只把 shape 标记成新的（某维标记为可广播），访问 `[..,0,..]` 和 `[..,1,..]` 指向同一块内存。`repeat`/`tile` 才真正复制 n 份、分配 n 倍内存。所以 GQA 的「复制对齐」几乎零开销。

---

### **F. Attention —— 因果注意力 + KV Cache** ⭐ 重点难点

  **Q23**（公式题）写出缩放点积注意力的公式。分母的 $\sqrt{d_k}$ 是干什么用的？为什么维度 $d_k$ 越大越必须除这个数？

  attention(Q,K,V) = Softmax( QK/$\sqrt{d_k}$  ) V , 进行缩放的，归一化防止训练爆炸

  【批改】公式对。但「防止爆炸」不准：$\sqrt{d_k}$ 是为了**抵消点积方差随维度增大而变大的问题**。点积是 $d_k$ 个数相乘再相加，方差≈$d_k$、标准差≈$\sqrt{d_k}$，维度越大分数越大，softmax 会进入饱和区（接近 one-hot），**梯度趋近 0、训练不动**；除以 $\sqrt{d_k}$ 把方差拉回约 1，让分布平缓、梯度健康。所以准确说法是「防止 softmax 饱和 / 梯度消失」，不是「爆炸」。

> 点积的本质是把向量里对应位置的数字**相乘再相加**：
>
> $q \cdot k = q_1 k_1 + q_2 k_2 + \dots + q_{d_k} k_{d_k} = \sum_{i=1}^{d_k} q_i k_i$
>
> 假设当前头维度 $d_k = 64$（标准差 $\sqrt{d_k} = 8$）。
> 当前词正在看词表里的两个候选词 A 和 B，计算出的原始点积差距因为累加被放大了：
>
> - 候选词 A 的原始点积得分：**$16.0$**
> - 候选词 B 的原始点积得分：**$0.0$**
>
> **不除以 $\sqrt{d_k}$（发生 Softmax 饱和 / 极度偏执）**
>
> 直接将原始得分送入 Softmax：
> $$
> P(A) = \frac{e^{16}}{e^{16} + e^0} = \frac{8886110}{8886110 + 1} \approx 0.9999999\\
> P(B) = \frac{e^0}{e^{16} + e^0} = \frac{1}{8886110 + 1} \approx 0.0000001
> $$
> **后果（训练瘫痪）**：
>
> 1. **分布走极端**：概率几乎变成了 `[1.0, 0.0]`（这就是所谓接近 One-Hot 的极值） 。
>
> 2. **梯度消失（梯度趋近于 0）**：Softmax 的导数公式是 $\frac{\partial P_i}{\partial x_i} = P_i(1 - P_i)$。
>    代入 $P(A) \approx 1$：
>
>    $\text{梯度} \approx 1 \times (1 - 1) = 0$
>
>    梯度直接变成了 0！这意味着反向传播时，**网络根本学不到任何东西，权重完全更新不动了**。


  **Q24**（概念题）什么是「因果注意力」？为什么 Decoder-Only 的 LLM 必须用因果 mask？如果训练时不加这个 mask，会发生什么灾难性后果？

  就是训练的时候给后面的token加上mask，只允许用前面的材料推理； 防止过拟合，没有泛化性

  【批改】前半句对，后半句「防止过拟合、没有泛化性」❌ **错**。真正原因是**信息泄露/作弊**：

LLM 的训练目标是自回归 next-token 预测——「看到 token₀..tokenᵢ，预测 tokenᵢ₊₁」。如果不加因果 mask，位置 i 就能直接看到右边的 tokenᵢ₊₁（即答案），等于把标签直接喂给模型，模型学到的是「抄答案」而不是「预测」。这与过拟合无关，而是任务定义本身被破坏。

后果：推理时本来就没有未来信息，训练与推理不一致（train-test mismatch），模型直接崩盘。


  **Q25**（代码题）训练时一次性把整句喂进去，如何用一行代码构造因果 mask？`-inf` 在 softmax 之后变成了什么？主对角线及其下方为什么得以保留？

  搞一个三角mask矩阵 ，softmax后变成0，因为没有mask，不是inf

  【批改】基本对，口诀记牢：`triu(1)` 把**主对角线以上（严格上三角）**全置 `-inf`，加到 score 上 → softmax 后 `exp(-inf)=0`，未来位置权重归零。主对角线及下方**没有被置 -inf，保持原值**，所以「自己 + 左边」保留、右边屏蔽。


  **Q26**（概念题）KV Cache 为什么能让逐 token 生成变快？如果不缓存，自回归推理的复杂度是多少？缓存之后又变成多少？

  推理的时候可以直接调用kv缓存，O(L^2), 缓存之后，O(L+M)

  【批改】对（按本书的简化口径）。更精确：不缓存时，第 t 步要把整段 t 个 token 重新算一遍 K/V，累计约 $O(L^2)$；缓存后每一步只算 1 个新 token 的 q/k/v、并把新 k/v 拼到 cache 末尾，每步线性、累计 $O(L)$。你写的「O(L+M)」意思是「每步新 token 的数量(1) + 已缓存长度」，方向对，统一写成 $O(L)$ 更标准。

> 这里的 **$L$ 指的是序列长度（Sequence Length）**，即**当前文本总共包含的 Token 数量（字数/词元数）** 。
>
> 在之前的张量形状 `(B, L)` 或 `(B, L, 768)` 里，那个代表句子长度的维度字母就是这个 $L$。


  **Q27**（代码题）`torch.cat([past_key_value[0], xk], dim=1)` 在干什么？为什么拼在 `dim=1`？为什么必须把「历史 KV」拼在「当前 KV」的**前面**而不是后面？

  在将历史kv拼接在当前kv上；不知道；当前kv是根据之前历史kv生成的

  【批改】前半对；`dim=1` 是**序列长度维（L 轴）**，即沿时间轴拼接。

但「当前 kv 是根据之前历史 kv 生成的」❌ **错**——当前这条 K/V 是**由当前新 token 自己投影出来的**，与历史无关。拼在前面是因为：历史在时间轴本来就排在前面，拼成 `[历史..., 当前]` 顺序才正确，且当前 token 的 q 必须能和「所有历史 + 自己」的 K 做点积，否则输入只有 1 个新 token，模型会瞬间失忆、看不到上文。


  Q28（对比题）因果 mask 和 `attention_mask` 都表现为「把某些位置打成 -inf」，它们挡的东西一样吗？各挡什么？分别在什么场景下才需要？

  因果mask防止模型学习到后面的内容；attention_mask 屏蔽掉没用的占位符；encoder only的场景，输入长度不一致的场景

  【批改】方向对，两处需修正：
    1. 因果 mask 挡的是「**未来**（位置 j>i）」，说成「防止学习到后面的内容」不算错，但更准的说法是「防止偷看未来」，它是 Decoder-Only 自回归结构的铁律，**训练和推理都始终需要**。
    2. attention_mask 挡的是「**padding**」（batch 内长短句补齐的 `<pad>` 占位符）。注意它**不只 encoder-only 场景**，任何**批量、句子长短不一**的输入（Decoder 训练时也同样）都需要。区分：一个管时间（因果 triu 生成），一个管填充（外部按位传入）。

> | 架构类型            | 代表模型                        | 核心任务                           | 是否使用因果 mask？                                          | 为什么？                                                     |
> | :------------------ | :------------------------------ | :--------------------------------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
> | **Encoder-Only**    | BERT, RoBERTa                   | 文本分类、情感分析、抽取式阅读理解 | **完全不用**                                                 | 它的任务是一口气读完整篇文字，**允许前后双向自由看**（每个词都能看左边也能看右边） 。 |
> | **Encoder-Decoder** | T5, BART, 原版 Transformer      | 机器翻译、长文摘要生成             | **半用半不用**： -  Encoder 侧：不用 -  Decoder 侧：**必须用** | Encoder 负责读懂源文本（双向看）；但 Decoder 负责逐字翻译目标语言，**同样不能偷看后面的答案，必须加因果 mask** ！ |
> | **Decoder-Only**    | GPT 系列, LLaMA, MiniMind, Qwen | 通用文本续写、对话生成             | **自始至终必须用**                                           | 全程都是单向自回归预测下一个词，从头到尾被因果 mask 管束 。  |


  **Q29**（概念题）QK-Norm 是什么？对谁做归一化？它和 Block 最外层的 Pre-Norm（RMSNorm）在「位置、对象、解决的问题」上有何区别？

就是在QK乘积之前进行一个RMSNORM归一化，对Q和K，这个是attention内部，pre是在自注意力和FFN之前；一个是QK向量，一个是整个向量768；

 一个防止QK相乘带来后面softmax的爆炸，一个是防止梯度消失爆炸 

  【批改】正确 ✅，补一句把它说完整：QK-Norm 是 Qwen2/3 的改进，对投影出来的 q、k 各做 RMSNorm，归一化对象是**每个头的 `head_dim=96` 维**（不是整条 768），放在 q·k 点积之前。对比：Pre-Norm 在 Block 最外层入口、对象是整条 768、解决深层梯度传播稳定；QK-Norm 在 Attention 核心、对象是每个头的 q/k、直接抑制点积过大导致的 softmax 饱和/溢出/loss 突刺。

> 假设当前输入的张量形状为 `(B, L, 768)`，我们以其中的一个 token 为例：
>
> **1. Pre-Norm：管的是整条 768 维（大门检票员）**
>
> - **对象**：这个 token 完整的 768 维向量 $x = [x_1, x_2, \dots, x_{768}]$。
> - **操作**：把这 768 个浮点数求均方根（RMS），然后统一缩放回均方根为 1 的尺度。
> - **作用**：深层网络里，残差主干（Residual Stream）经过 8 层甚至几十层不断相加累积，整体数值会越积越大；Pre-Norm 负责在进入每个 Block 前把它压平，**防止主干梯度在反向传播时爆炸或消失**。
>
> **2. 投影分头：768 维被切成了多份**
>
> 紧接着，通过全连接层投射后，向量被切开成了多个头（以 $q$ 为例，有 8 个头，每个头 96 维）：
> $$
> \mathbf{q}_{\text{总}} =
> \left[
> \underbrace{q^{(1)}_1, \ldots, q^{(1)}_{96}}_{\text{第 1 个头}},
> \quad
> \underbrace{q^{(2)}_1, \ldots, q^{(2)}_{96}}_{\text{第 2 个头}},
> \quad
> \ldots,
> \quad
> \underbrace{q^{(8)}_1, \ldots, q^{(8)}_{96}}_{\text{第 8 个头}}
> \right]
> $$
> **3. QK-Norm：管的是局部的 96 维（微观刹车片）**
>
> - **对象**：它**不再**跨越整个 768 维求平均，而是**在每个头内部的 96 维独立求 RMSNorm**：
>   - 对“第 1 个头”的 96 维做一次 RMSNorm；
>   - 对“第 2 个头”的 96 维做一次 RMSNorm；
>   - ...各个头各自管好自己的 96 维。
> - **作用**：即使外面的 768 维被 Pre-Norm 约束得很标准，但在经过线性变换 $W_q, W_k$ 后，某些特定头内部的数值依然可能异常膨胀；在它们做点积 $q \cdot k^T$ 之前，QK-Norm 独立地把每个头的 96 维重新刹住车。


  Q30（概念题）为什么 KV Cache 只缓存 K 和 V，**坚决不缓存 Q**？请从「因果注意力」的铁律出发解释。

  因为Q只会用到一次，就是在生成下一个token的时候，	q是，v是加权

  【批改】方向对，但表述乱了（「q是，v是加权」写岔了）。由因果铁律「**后面的能看前面，前面的不能看后面**」直接推出：Q 是「当前词用来提问」的向量，只服务于当前这一步生成，用完即弃——历史的词不能回头向未来提问，所以过去的 Q 以后永远没人再用。而 K/V 是「被检索的资料」，后续每生成一个 token 都要反复读取所有历史 token 的 K、V，必须持久缓存。存 Q 纯属白占显存。

---

### **G. FeedForward —— SwiGLU**

  Q31（公式题）写出原始 Transformer 的 FFN 公式，再写出 MiniMind 的 SwiGLU 公式。两者结构上最大的差异是什么（多了一个什么、激活函数挪到哪了）？

原始：x = down( relu( up(x) ) )   SwiGLU: x = down( swiglu(upgate(x))*up(x) )

多了一个gate函数，激活函数在gate之后

  【批改】基本对。把名字理顺即可：SwiGLU 的标准写法是 `down_proj( SiLU(gate_proj(x)) ⊙ up_proj(x) )`——你写的 `swiglu(upgate(x))` 应为 `SiLU(gate_proj(x))`，且是它与**不激活的 up 分支逐元素相乘（⊙）**。原始 FFN 写成 `down(ReLU(up(x)))` = 两个矩阵，对。

最本质的差异就是你说的：**多出第三个矩阵 gate_proj，激活从「对唯一升维结果」换成「门控分支」**。

  **Q32（概念题）**SwiGLU 有三个投影 `gate_proj` / `up_proj` / `down_proj`，它们的维度（输入→输出）各是什么、各自的角色是什么？为什么 gate 分支要过 SiLU 激活，而 up 分支不过？

前两个：768-->768*4 down：768 * 4-->768

 up和gate升维，down降维

因为up分支是用来保留原有特征的，

  【批改】❌ **维度错了**。`intermediate_size = 2432`（约 3.2×768），不是 768×4=3072（那是传统 4×ReLU 的扩张）。
  - `gate_proj`：768 → 2432
  - `up_proj`：768 → 2432
  - `down_proj`：2432 → 768
    「gate/up 升维、down 降维」对。为什么 gate 过激活而 up 不过，你只答了 up 半句，补 gate 半句：gate 是「开关/权重」，必须过 SiLU 才能在 0 附近**平滑可微**地控制放行强度；up 是「值/内容」，保留原始线性信息即可，两者相乘 = 对值做选择性加权。

  Q33（概念题）SiLU（也叫 Swish）的表达式是什么？「门控（GLU）」带来什么好处，为什么同等参数量下比单纯 ReLU 的 FFN 效果好？

不知道；带来好处：门控相当于一个系数

  【批改】SiLU 你没写，记一下：$\text{SiLU}(x)=x\cdot\sigma(x)=\dfrac{x}{1+e^{-x}}$（也叫 Swish）。「门控相当于系数」方向对，补完整：这个系数是**选择性放行**——大则放大、小则抑制，等价于给每个特征维配一个可学习的平滑开关；而且 GLU 用更小的扩张系数（约 3.2× 而非 4×）来抵消多出的那个 gate 矩阵，所以同等参数量下表示力更强。

  Q34（计算题）在 `intermediate_size=2432` 下，MiniMind 每层 FFN（gate/up/down 三个矩阵）大约多少参数？如果换成传统 ReLU FFN（升维到 4×hidden=3072、只有两个矩阵），参数是多少？两者规模为什么能做到「相当」？

2432* 768 * 768 * 3 ；768 * 3072 * 768 * 2 隐藏层变少了

  【批改】❌ **算式写错了**：每个矩阵的参数量是「输入维 × 输出维」**乘一次**，你多乘了一个 768。
  - 单个矩阵：768 × 2432 ≈ 187 万
  - SwiGLU 三个矩阵（gate+up+down）：3 × 768×2432 ≈ **5.6M**
  - 传统 4×ReLU 两个矩阵：2 × 768×3072 ≈ **4.7M**
    你写的 `2432×768×768×3` 和 `768×3072×768×2` 都多乘了一遍 768。「隐藏层（扩张系数）变少了」对（3.2× vs 4×）——这正是两者规模相当的原因：GLU 多一支门控、少一点宽度，最终和 4×ReLU 打平。

  Q35（概念题）为什么说 FFN 是「对每个位置独立加工、不跨 token 沟通」？这和 Attention 的「跨 token 沟通」形成怎样的分工？

一个在 L 维度， 一个在 embeding 维度？

  【批改】方向对 ✅，说完整：Attention 是「横向沟通」，在**序列维 L** 上让 token 互相看、建立依赖；

FFN 是「纵向加工」，在**特征维（hidden_size=768）**内对每个位置独立做「升维-激活-降维」，位置之间互不干涉。

分工：Attention 先搬运上下文信息，FFN 再对每个位置收集到的信息做非线性变换与知识存储。小提醒：「embeding 维度」准确说应是「hidden_size=768 的特征维度」。

> ## 1. Attention 是「横向沟通」（在序列维 $L$ 上开会）
>
> - **动作**：3 个人聚在会议室里，面对面交换情报。
> - **过程**：
>   - `"iPhone"` 告诉 `"苹果"`：“我是电子产品，不是水果。”
>   - `"发布了"` 告诉 `"苹果"`：“你是动作的主体，是家科技公司。”
> - **特点**：数据**跨越了不同的 token（跨越 L 轴）**发生混合。通过自注意力加权，“苹果”吸收了后文“发布了”和“iPhone”的信息。
> - **结果**：会议结束时，“苹果”手里的档案袋被塞入了上下文线索，但**此时只是单纯地把别人的话摘抄了过来，还没来得及消化理解**。
>
> ## 2. FFN 是「纵向加工」（在特征维 768 内独立思考）
>
> - **动作**：开完会后，3 个人**各自回到自己的独立工位上，互相拉上帘子，不准再交流**。
> - **过程**：
>   - 坐在工位上的“苹果”，只对着自己手里那份 768 维的档案袋深思：
>     - **升维检索知识**：将 768 维拉伸到 2432 维，激活大脑（模型参数）中关于“加州库比蒂诺、市值、乔布斯、智能手机”等长期记忆；
>     - **门控筛选过滤（SwiGLU）**：把无关的水果、农业概念过滤掉，强化商业科技特征；
>     - **降维提炼结论**：重新把核心思想浓缩回 768 维。
>   - **与此同时**：“发布了”和“iPhone”也在各自的工位上做着完全相同的思考流程。**“苹果”怎么思考，绝对不会改动“iPhone”工位上的任何一个数字**。
> - **特点**：完全在每个 token 自身的 768 个特征内部（沿着特征轴）做非线性提炼与知识联想，**位置之间完全互不干涉、互不知情**。

---

### **H. MiniMindBlock —— Decoder Block 组装**

  Q36（结构题）不看代码，默画单个 `MiniMindBlock` 的内部数据流：按顺序标出两个归一化各叫什么、分别接在哪个子层之前、两处残差各把哪个值加回来。

(B,L,768) --> RMS --> attention  --> + 残差 --> RMS  --> MLP --> + 残差 --> 输出

不都是RMSnorm吗，一个接在attention层，一个在mlp层之前，当然attention内部有QKnorm

  【批改】数据流顺序对 ✅，但按题目要求补齐两处细节：

① 两个 Norm 各叫 `input_layernorm`（接在 Attention 前）、`post_attention_layernorm`（接在 FFN/MLP 前），不只是「都是 RMSNorm」；

② 两处残差加回的值不同——第一处加回**最初的 x**，第二处加回**第一子层的输出 x₁**。画出 `x₁ = x + Attention(Norm(x))`、`out = x₁ + FFN(Norm(x₁))` 就满分了。

  **Q37（概念题）**为什么 Block 里有两个 Norm（`input_layernorm` 和 `post_attention_layernorm`）？它们各自归一化的是哪一阶段的向量？归一化维度是多少——和 Attention 内部的 QK-Norm 有什么不同？

一个用来子层归一化，第二个是加了残差之后继续归一化；维度都是(B,L,768)

qknorm是对q，k的64维进行归一化；他们是对整个768进行归一化

  【批改】两处要纠正：
  1. ❌ QK-Norm 归一化的是**每个头 `head_dim=96`** 维，不是 64（96 = 768 / 8 个 q 头；64 是别的配置，别记混）。
  2. 两个 Block-Norm 归一化的是**每个 token 自己的 768 维（最后一个特征维度）**，说「维度是 (B,L,768)」不准确——RMSNorm 只沿最后一维求均方根、逐 token 独立地做，不跨 B、L 操作。

    补充：`input_layernorm` 归一化「进入 Attention」的向量，`post_attention_layernorm` 归一化「进入 FFN」的向量；你说的「加了残差之后再归一化」方向对。

  **Q38（概念题）**残差连接（Skip Connection）的作用是什么？为什么说「Pre-Norm 下残差主干是干净的直通路径」，而 Post-Norm 做不到这一点？

可以防止梯度消失，不知道

  【批改】前半对，后半「Pre-Norm 干净直通」补上：残差 `x_out = x + Sublayer(Norm(x))` 给梯度一条「乘 1」的直通旁路，反向传播梯度几乎无损穿过任意层，所以深层不消失/爆炸。

之所以 Pre-Norm 的残差主干「干净」：norm 放在子层内部、残差之前，主干里流动的始终是**未归一化的原始 x**；而 Post-Norm 把 norm 放在残差之后，主干本身被 norm 反复拉扯、梯度回传还要穿过 norm，深层易炸、训练不稳。这就是现代 LLM 全用 Pre-Norm 的原因。

> ## 1. Post-Norm（原始 2017 Transformer 的设计）
>
> $x_{t+1} = \operatorname{Norm}\bigl(x_t + F(x_t)\bigr)$
>
> - **数据流向**：原始输入 $x_t$ 和计算出来的增量 $F(x_t)$ 相加后，**主干道上的数据被立刻送进 Norm 做强行揉搓和缩放** 。
> - **弊端**：$x_{t+1}$ 已经不是纯净的原始加法，主干道每一层都在被 Norm 强制重置均值和方差 。
>
> ## 2. Pre-Norm（现代 LLM 的标准设计）
>
> $x_{t+1} = x_t + F\bigl(\operatorname{Norm}(x_t)\bigr)$
>
> - **数据流向**：Norm 被搬到了子层 $F$ 的大门前。主干道上执行的仅仅是纯粹的**加法**：$x_t + \Delta x$ 。
> - **好处**：主干道上流动的始终是纯粹的累加数据，从来没有被 Norm 这一关卡硬性拦截修改过 。
>
> 【主干道（纯加法）】 原始 x ───────────────────────────────▶ (+) ──▶ 新 x（没被 Norm！）
>                                 │                            ▲
>                                 │ (分流复制一份)              │
>                                 ▼                            │
> 【匝道副路】             [ input_norm ] ──▶ [ Attention ] ───┘

  Q39（代码题）`forward` 里 attention 和 mlp 为什么要把 `present_kv` 透传出去？8 层 Block 的 KV Cache 是怎么贯穿的——是共享同一份，还是每层各存各的？

传出去做下一个生成token的KVcache；共享同一份

  【批改】前半意思对（透传出去，供下一轮推理拼接），但❌ **「共享同一份」错**：KV Cache 是**每层各存各的**、互不共享。每一层都有自己独立的 K/V，`self_attn` 返回的 `present_kv` 只是本层的新 K/V，`MiniMindModel` 把 8 层各自的结果收集成列表，下一轮再按层对应喂回。8 层的 cache 通过 `presents` 列表贯穿，各层只拼自己那层的缓存。

> **绝对不是只输出最后一层的 KV，而是把全部 8 层的 KV 打包成一个长度为 8 的列表一起返回出来 ！**
>
> 如果只存最后一层，其他 7 层的记忆就会全部丢失，下一轮推理模型依然会瘫痪 。
>
> ------
>
> ## 为什么每一层必须有自己专属的 KV？
>
> 8 个 Block 是一个**自底向上的抽象层级系统** ：
>
> - **第 1 层 Block**：它的权重算出来的是“浅层语法/搭配级别”的 $K_1, V_1$；
> - **第 4 层 Block**：它的权重算出来的是“代词指代/短语级别”的 $K_4, V_4$；
> - **第 8 层 Block**：它的权重算出来的是“复杂逻辑推理级别”的 $K_8, V_8$。
>
> **不同层的语义空间和权重矩阵截然不同** ：
> 当第 1 层在思考时，它**只能查阅第 1 层过去的历史记忆**；你如果把第 8 层的向量硬塞给第 1 层，第 1 层根本看不懂。所以每一层都必须有自己独立的一套 KV 账本 。

  Q40（陷阱题）第二处残差连接，加回来的是「最初输入的 x」还是「第一子层的输出 x₁」？为什么？

第一层输出的

  【批改】对 ✅。加回来的是**第一子层的输出** $x_1 = x + \text{Attention}(\text{Norm}(x))$，不是最初 x。每个子层各自带残差，前一个子层输出作为后一个的残差基线，像接力一样串联：$\text{out} = x_1 + \text{FFN}(\text{Norm}(x_1))$。


---

  👇 先停在这里，自己答完再往下看答案。

---

参考答案

  Q23

$$
  \text{Attention}(Q,K,V)=\text{Softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

  点积 $q\cdot k$ 是 $d_k$ 个数逐项相乘再相加，结果方差约为 $d_k$，标准差约为 $\sqrt{d_k}$。维度越大，点积数值越大，softmax 会进入饱和区（接近 one-hot），梯度趋近于 0，训练不动。除以 $\sqrt{d_k}$ 把分数的方差拉回约 1，让 softmax 分布更平缓、梯度更健康。

  Q24

  因果注意力 = 位置 i 只能看到自己及左边的 token（0..i），严禁偷看右边（未来）。根本原因：LLM 的训练目标是自回归 next-token 预测——「看到 token₀..tokenᵢ，预测 tokenᵢ₊₁」。如果不加 mask，位置 i 就能直接看到 tokenᵢ₊₁ 的答案，等于把标签喂给模型（信息泄露/作弊），模型学会的是「抄答案」而不是「预测」，推理时（本来就没有未来信息）直接崩盘。

  Q25

  `scores += torch.triu(torch.full((L, L), -inf), diagonal=1)`。`triu(1)` 把主对角线以上（严格上三角）全置 -inf，加到 score 上。softmax 后 `exp(-inf)=0`，未来位置权重归零；主对角线及以下没有被置 -inf，保持原值，所以「自己 + 左边」保留、「右边」屏蔽。

  Q26

  不缓存时，每生成一个 token 都要对整段历史重新算一遍 K/V：第 t 步要算 t 个 token，总共约 $O(L^2)$。缓存后每一步只算 1 个新 token 的 q/k/v，把新 k/v 拼到 cache 末尾即可，每步 $O(L)$，总共 $O(L)$。这就是「推理变快」的本质。

  Q27

  它把 cache 里缓存的历史 K/V，与当前刚算出的新 token 的 K/V，沿**序列维度（L 轴，即 `dim=1`）**拼接成新的完整序列。必须这么做是因为：当前 token 的 q 需要和「所有历史 + 自己」的 K 做点积才能看到完整上文，否则输入只有 1 个新 token、模型会瞬间失忆。拼在「前面」是因为历史在时间轴上本来就排在前，要保证拼接后 `[历史..., 当前]` 顺序正确。

  Q28

  不一样，两者挡的东西完全不同：
  - **因果 mask** 挡「未来」（位置 j>i），是 Decoder 结构本身的铁律，训练和推理都始终要。
  - **attention_mask** 挡「padding」（batch 内长短句补齐的 `<pad>` 占位符），只在批量处理、句子长短不一时需要，防止 pad 污染真实语义。
    一个管时间，一个管填充，代码里前者用 `triu` 生成、后者由外部传入按位屏蔽。

  Q29

  QK-Norm 是对投影出来的 q、k 各自（每个头 `head_dim=96` 维）做 RMSNorm，放在 q·k 点积**之前**。而 Pre-Norm 是在 Block 最外层、对整条 `768` 维向量、在 Attention/FFN 入口做。区别：Pre-Norm 解决深层梯度传播稳定；QK-Norm 直接抑制 q·k 点积数值过大导致的 softmax 饱和、溢出与 loss 突刺，利于长序列训练稳定。

  Q30

  由因果铁律「后面的能看前面，前面不能看后面」直接推出：Q 是「当前词用来提问」的，只在当前这一步生成时使用一次，用完之后未来的任何步骤都**再也不会**回头看历史的 Q（历史词不能向未来提问），所以 Q 用完即弃。而 K、V 是「被检索的资料」，后续每生成一个 token 都要反复读取所有历史 token 的 K、V，必须持久缓存。存 Q 纯属白占显存。

  Q31

  原始 Transformer：$\text{FFN}(x) = W_2\cdot\text{ReLU}(W_1 x + b)$，两个矩阵，升维→ReLU→降维。

  SwiGLU：$\text{FFN}(x) = \text{down\_proj}\big(\text{SiLU}(\text{gate\_proj}(x)) \odot \text{up\_proj}(x)\big)$，三个矩阵。

  最大差异：**多出一个 `gate_proj`（第三个矩阵）**，且激活不是作用在单一升维结果上，而是「门控分支过 SiLU 后，与另一条值分支逐元素相乘」。

  Q32

  - `gate_proj`：768 → 2432，产出门控系数，过 SiLU；
  - `up_proj`：768 → 2432，产生「值/内容」，不过激活；
  - `down_proj`：2432 → 768，把相乘结果降回 hidden_size。

  gate 必须过激活，因为它扮演「开关/权重」角色，需要在 0 附近平滑、可微地控制放行强度；up 是未经激活的原始特征，两者逐元素相乘 = 对值做选择性加权。

  Q33

  $\text{SiLU}(x) = x\cdot\sigma(x) = \dfrac{x}{1+e^{-x}}$。光滑、单调、无上界、下界约 -0.28（几乎非负，比 ReLU 平滑且保留小幅负值信息）。

  「门控」的好处：让网络**选择性放行**——gate 系数小则抑制、大则放大，等价于给每个特征维一个可学习的平滑开关。GLU 类（尤其 SwiGLU）在同等参数量下普遍优于 ReLU，是 LLaMA/Qwen 等主流标配。

  Q34

  - SwiGLU：$3 \times 768\times2432 \approx 5.6\text{M}$（gate + up + down）。
  - 传统 4x ReLU：$2 \times 768\times3072 \approx 4.7\text{M}$。

  能做到相当的原因：GLU 虽多一个矩阵，但通常用更小的扩张系数（约 2.7～3.2 倍，如 2432）来抵消；ReLU 用 4 倍。最终二者参数量同一个量级，GLU 用「多一支门控、少一点宽度」换来更好的表示能力。

  Q35

  FFN 在每层**对每个 token 的 768 维向量独立**做升维-激活-降维，位置之间互不干涉（不存在 L 轴上的交互），是「纵向加工」；Attention 才负责「横向沟通」，让 token 之间交换信息、建立依赖。

  分工：先由 Attention 搬运上下文信息，再由 FFN 对每个位置收集到的信息做非线性变换与知识存储/提取。

  Q36

  ```
          ┌──────────────────────────────────────────────────┐
  x ──▶ ① input_layernorm ──▶ ② Attention ──▶ ③ (+x 残差) ──┼──▶ ④ post_attention_layernorm ──▶ FFN ──▶ (+x₁ 残差) ──▶ out
          └──────────────────────────────────────────────────┘
  ```

  顺序四步：① 对输入 x 做 Pre-Norm（`input_layernorm`）→ ② 多头因果自注意力（同时返回 `present_kv`）→ ③ 与残差 x 相加 → ④ 再 Pre-Norm（`post_attention_layernorm`）→ FFN（SwiGLU）→ 与残差相加。两个关键点：**Pre-Norm（norm 在子层之前）** + **每个子层各自带残差**。

  Q37

  两个 Norm 分别接在每个子层入口：`input_layernorm` 归一化「进入 Attention」的向量，`post_attention_layernorm` 归一化「进入 FFN」的向量。二者都归一化**整条 `hidden_size=768`**（RMSNorm，token 级整条向量）；而 Attention 内部的 QK-Norm 是**每个头 `head_dim=96`、在点积之前**，层级不同。目的：8 层残差不断累加会让数值越来越大，每进一个子层前先把尺度重新压平，保证训练稳定。

  Q38

  残差 `x_out = x + Sublayer(Norm(x))` 给梯度一条「乘 1」的直通旁路，反向传播时梯度能几乎无损穿过任意层，避免深层网络梯度消失/爆炸，所以 8 层甚至上百层都能训。Pre-Norm 把 norm 放在子层内部、残差之前，残差主干里流动的始终是**未归一化的「干净 x」**；Post-Norm 把 norm 放残差之后，主干本身被归一化反复拉扯、梯度回传要穿过 norm，深层易炸、训练不稳。

  Q39

  自回归推理逐 token 生成，**每一层都要缓存自己那层的 K/V**。`forward` 里 `self_attn` 返回 `present_kv` = 本层刚算出的新 K/V，Block 原样透传出去；`MiniMindModel` 把 8 层各自的 `present` 收集成列表，下一轮推理时作为 `past_key_values` 喂回对应层去拼接。所以是「**每层各存各的**」独立 cache，层与层之间不共享，靠 `presents` 列表在 forward 里贯穿整个网络。

Q40

   加回来的是**第一子层的输出** $x_1 = x + \text{Attention}(\text{Norm}(x))$，不是最初 x。正确公式：$\text{out} = x_1 + \text{FFN}(\text{Norm}(x_1))$。每个子层各自带一个残差，前一个子层的输出作为后一个子层的残差基线，像「接力」一样串联；若两处残差都直连最初 x，就破坏了这种逐子层叠加的结构（代码里也不是这么写的）。

---

### **I. MiniMindModel —— 主干网络**

  Q41（代码题）MiniMindModel.forward 的第一句是：

```python
start_pos = past_key_values[0][0].shape[1] if past_key_values[0] else 0
```

  它在算什么？`past_key_values[0][0]` 里的两个 `[0]` 分别取的是什么？什么情况下 `start_pos` 会是 0？

第一个是当前位于的block层，第二个是去除KV当中的K；只有prompt的时候

  【批改】基本对 ✅。两处微调：

① 第一个 `[0]` 不是「当前所在层」，而是**第 0 层（最浅层）**——用任何一层数长度都一样，代码取了第 0 层；

②「只有 prompt」不够准，准确是**cache 为空时**（第一轮 Prefill，`past_key_values[0]` 为 `None`）才等于 0。

  **Q42（代码题）**为什么要这样切 RoPE 位置表：

```python
position_embeddings = (self.freqs_cos[start_pos:start_pos+seq_len],
                       self.freqs_sin[start_pos:start_pos+seq_len])
```

  为什么不从 0 开始切？这个 `start_pos` 偏移到底解决了什么问题？如果漏掉偏移、每次都从 0 切，会发生什么？

因为在模型在补齐下一个token之后，这个位置就变了；start_pos保证每次都能切掉正确的位置；会偏移导致ROPE位置编码不正确

  【批改】方向对 ✅，补说透：新 token 的**绝对位置**不是 0，而是 `start_pos`（前面已缓存多少个）。

RoPE 烙的是「绝对位置的角度」，表按 0..32767 预排，必须切 `[start_pos: start_pos+seq_len]` 才对得上。你写的「偏移导致位置编码不正确」对，本质就是新 token 被错当成位置 0 来旋转。 

  **Q43（概念题）**`embed_tokens` 之后为什么要接一个 `dropout`？它在训练和推理（`model.eval()`）两个阶段的行为一样吗？

防止过拟合，增强泛化性；不一样，训练需要，推理不需要

  【批改】对 ✅。补一句：推理（`model.eval()`）时 Dropout 自动失效、不做随机丢弃，否则输出带随机扰动、每次结果都不一样。

  **Q44（概念题）**MiniMindModel.forward 一共返回 3 个东西：`hidden_states`、`presents`、`aux_loss`，分别是什么、有什么用？其中 `aux_loss` 在 Dense 版（`use_moe=False`）里是什么？为什么还要把它返回来？

特征向量，最后用来生成token；存的kv向量，存进kvcache，方便下一个token生成；训练损失，训练用；

不知道

  【批改】前两个对 ✅，但 `aux_loss` ❌ **不是「训练损失」**。它是 **MoE 的负载均衡损失**，Dense 版（`use_moe=False`）里是 **0（或 None）**，不起作用。之所以还返回，是为了**统一接口**——训练主流程无论 MoE 与否都从 forward 里拿一个 aux_loss 加进总 loss，Dense 版自动忽略。你后半句「不知道」正是考点，记牢。

  **Q45（概念题）**`for layer, past_kv in zip(self.layers, past_key_values)` 这个 `zip` 在干什么？它体现了 KV Cache 的什么结构特点——8 层是共享同一份 cache，还是各存各的？

绑定在一起，方便后面循环用；每一层都有kvcache，提取不同语义，各存各

  【批改】对 ✅。`zip` 把「第 i 层 Block」和「第 i 层的 cache」一一配对送入；「各存各的、不同层提取不同语义」都对。补一句：不同层语义空间不同，第 i 层只能读第 i 层自己的历史 K/V，别层的塞给它它「看不懂」。

  **Q46（流程题）**不看代码，口述 MiniMindModel 的一次完整前向：从拿到 `input_ids` 到返回 `hidden_states, presents, aux_loss`，中间按顺序经过哪几步？每步的输入→输出形状分别是什么？

input_ids(B,L) --> embeding (B,L,768)--> attention+FFN(RMSnorm, residual inside) (B,L,768)--> norm return

  【批改】主干路线对，但**漏了 4 个关键步骤**。用五步框架记：

①算 `start_pos`（缓存长度）；

②`embed_tokens` 查表 `(B,L)→(B,L,768)` 并过 dropout；

③切 RoPE `freqs[start_pos:start_pos+seq_len]`；

④逐层 `zip` 循环、每层收集 `present` 进 `presents`；

⑤Final RMSNorm 后返回三者。你只写了「embedding→attention/FFN→norm return」，丢了 start_pos、RoPE 切片、presents 收集这三个重点。	 

  Q47（重点概念题）对比 **Prefill（首次喂入 prompt）** 与 **Decode（逐 token 生成）** 两次调用 forward：

| 项目 | Prefill 阶段 | Decode 阶段 |
|---|---|---|
| `input_ids` 形状 | b,l | b,l |
| `start_pos` 取值 | 0 | l |
| `past_key_value` 是什么 | 0 | l |
| 单个 Block 内 K/V 拼接前后的长度 | 0 | l |
| 单次计算量 | l | 1 |

  【批改】`start_pos` 和「计算量」两格对 ✅，其余要改：

  - `input_ids`：Prefill `(1, L)` 对；Decode 是 **`(1, 1)`（单个新 token）**，不是 `(b, l)`——你两格都写成 b,l 了。
  - `past_key_value`：Prefill 是 **`None`（空 cache）**，Decode 是 **上一轮的 `presents`（8 层 KV 列表）**，不是「0」「l」。
  - 「K/V 拼接前后」：Prefill **0 → L**，Decode **L_old → L_old+1**，不是单独的「0」「l」。

  核心理解：Prefill 一次性把整段 prompt 编码（cache 从无到有），Decode 每次只算 1 个新 token、把它的 K/V 拼到 cache 末尾。

   **Q48（概念陷阱题）**8 层 Block 全部跑完后，为什么还要再来一次 `self.norm(hidden_states)`（Final RMSNorm）？Pre-Norm 结构下每一层入口不都已经做好归一化了吗，为什么出厂前还要归一次？

跑完之后，再对隐藏特征就行norm，为后面

不知道

  【批改】只说「为后面 norm」太含糊 ❌。核心：Pre-Norm 只归一化「进入子层的那份」，而**残差相加回主干的值不再被归一化**，8 层残差一直累加、数值越积越大。Final RMSNorm 是在出厂（喂给 `lm_head`）前把主干**再压回稳定尺度**，否则 logits 范围会漂、softmax/交叉熵不稳。一句话：Pre-Norm 管「层间梯度稳定」，Final Norm 管「输出尺度规整」。

```
# ==================== 第 0 层 Block ====================
# 假设主干数据一路累加到了 x_0 (数值模长为 2.0)
x_0 = residual + delta_attn + delta_ffn  # 此时 x_0 = 2.0

# ==================== 进入第 1 层 Block ====================
# 数据 x_0 (大小为 2.0) 刚踏进第 1 层的大门：

# 步骤 1：先备份主干道！
residual_1 = x_0  # ★★★ 注意：备份下来的依然是没被 Norm 过的原始 2.0！

# 步骤 2：虽然这里调用了 input_layernorm，但请看它的受害者是谁：
normed_x = self.input_layernorm(x_0)  # <-- 只有这个局部变量 normed_x 被拉成了 1.0！
delta_1 = self.self_attn(normed_x)  # <-- Attention 拿着 1.0 去算，算出的增量比如是 0.5

# 步骤 3：残差相加更新主干道：
x_1 = residual_1 + delta_1  # ★★★ 核心真相！
#     ^^^^^^^^^^
# 这里拿来相加的，是步骤 1 里备份的原始 residual_1 (2.0)！
# 算出来的结果是：2.0 + 0.5 = 2.5！
```

   Q49（概念题）RoPE 的 cos/sin 是「初始化时预计算一整张大表，前向时切片」这种设计。相比「每步前向临时算一遍三角函数」，这样有什么好处？它和 KV Cache 的 `start_pos` 机制又是怎么配合起来的？

空间换时间

start_pos保证每次都切到正确位置

  【批改】基本对 ✅。「空间换时间」到位（预计算大表，省每步重复的三角运算），「start_pos 保证切对位置」也对。补「配合」的完整说法：KV Cache 让序列绝对位置单调递增，新 token 的绝对位置就是 start_pos；表按绝对位置索引，切 `[start_pos:...]` 就天然拿到正确角度，历史部分完全不用重算。

### **J. MiniMindForCausalLM —— 顶层 + generate**

   Q50（代码题）训练时 loss 的核心是「错位一位」：

```python
x = logits[..., :-1, :]
y = labels[..., 1:]
loss = F.cross_entropy(x.reshape(-1, 6400), y.reshape(-1), ignore_index=-100)
```

   为什么要错位？如果直接把 `logits` 和 `labels` 原样对齐去算 loss，结果会怎样？

因为logtis是0-n-1

label是1-n

完全对不上，loss爆炸

  【批改】前半句对 ✅（logits 对应 0..n-1 的预测，labels 对应 1..n 的真标签），但❌ **「loss 爆炸」说法不准**。错位是「预测下一个词」的任务定义本身：位置 i 的 logits 预测 i+1，所以要「去掉最后位置的 logits、去掉第一个位置的标签」。若直接对齐，模型学到的是「复述当前词」而非「预测下一个词」，是**任务被破坏 / 学到错误目标**，不是 loss 爆炸。

   Q51（概念题）`F.cross_entropy(..., ignore_index=-100)` 里的 `ignore_index=-100` 是干什么用的？`labels` 里哪些位置会是 -100？这些位置为什么不该参与 loss？

不知道

  【批改】❌ 空白，记牢：`ignore_index=-100` 让交叉熵**跳过标签等于 -100 的位置**（不算 loss、不回传梯度）。这些 -100 通常是 **padding 补齐的 `<pad>` 占位符**，是填充不是真实文本，拿它们算 loss 会污染模型。有时也用来标「这部分不训练」。

   Q52（代码题）为什么算 loss 之前，要把 logits 和 labels 分别 `reshape(-1, 6400)` 和 `reshape(-1)`（拉平成二维 / 一维）？不拉平的话能算吗？

能算，比较麻烦？

  【批改】方向对 ✅（能算但麻烦），补完整：`cross_entropy` 期望输入 `(N, C)` + `(N,)`，reshape 把 `(B, L-1, 6400)`/`(B, L-1)` 拉平成 `(B*(L-1), 6400)`/`(B*(L-1),)`，意思是「把每句话每个位置都当独立样本」，所有位置一起贡献 loss。不拉平也能手写循环，但 reshape 后一次向量化调用，高效简洁。   

> ## 例子：拉平前的数据长相
>
> 假设当前训练批次极其微小：
>
> - **批大小 $B = 2$**（一共 2 句话）；
> - **错位后的序列长度 $L - 1 = 3$**（每句要预测 3 个位置）；
> - **词表大小 $C = 4$**（词表里只有 4 个字：`0:我, 1:爱, 2:写, 3:代码`，对应 MiniMind 里的 6400）。
>
> 此时参与算分的数据形状是：
>
> - 预测分数 `x`：形状为 `(2, 3, 4)`（2 句话，每句 3 个位置，每个位置 4 个得分）
> - 真实答案 `y`：形状为 `(2, 3)`（2 句话，每句 3 个位置的标准答案）
>
> ```python
> x (logits) = 
> [
>   [ [2.1, 0.5, 0.1, 0.3],   # 句子1, 位置0 的4个得分
>     [0.2, 3.4, 0.1, 0.8],   # 句子1, 位置1 的4个得分
>     [0.1, 0.3, 2.9, 0.5] ], # 句子1, 位置2 的4个得分
> 
>   [ [1.8, 0.2, 0.4, 0.1],   # 句子2, 位置0 的4个得分
>     [0.1, 0.5, 3.1, 0.2],   # 句子2, 位置1 的4个得分
>     [0.3, 0.2, 0.1, 4.0] ]  # 句子2, 位置2 的4个得分
> ]
> 
> y (labels) = 
> [
>   [0, 1, 2],                # 句子1 对应的真实正确答案编号
>   [0, 2, 3]                 # 句子2 对应的真实正确答案编号
> ]
> ```
>
> ## `reshape` 之后发生了什么？
>
> 代码执行：
>
> ```python
> x_flat = x.reshape(-1, 4)  # 对应实际代码中的 reshape(-1, 6400)
> y_flat = y.reshape(-1)  # 对应实际代码中的 reshape(-1)
> ```
>
> PyTorch 的 `-1` 会自动把前面的维度拍平合并（$2 \times 3 = 6$） ：
>
> - **`x_flat` 变成了标准的二维矩阵 `(6, 4)`** ；
> - **`y_flat` 变成了一维数组 `(6,)`** 。
>
> ```python
> x_flat (形状 6, 4):                    y_flat (形状 6):
> 第 0 题: [2.1, 0.5, 0.1, 0.3]  ───对齐──▶ 正确答案: 0
> 第 1 题: [0.2, 3.4, 0.1, 0.8]  ───对齐──▶ 正确答案: 1
> 第 2 题: [0.1, 0.3, 2.9, 0.5]  ───对齐──▶ 正确答案: 2
> 第 3 题: [1.8, 0.2, 0.4, 0.1]  ───对齐──▶ 正确答案: 0
> 第 4 题: [0.1, 0.5, 3.1, 0.2]  ───对齐──▶ 正确答案: 2
> 第 5 题: [0.3, 0.2, 0.1, 4.0]  ───对齐──▶ 正确答案: 3
> ```
>
> 拉平之后**彻底抹平了结构界限**，变成了 **6 道独立的四选一单选题（$N = 6, C = 4$）** 。

Q53（概念题）推理时为什么只取 `logits[:, -1, :]` 这一个位置，而不是像训练那样把整句所有位置都处理掉？

不知道

  【批改】❌ 空白，记牢：推理是「看完整个 prompt/已生成序列，只要预测下一个词」。**最后一个位置**的 logits 就是「看到前面所有 token 后，下一个 token 是什么」的分数（因果注意让它看到全部前文）。前面位置的「下一个词」早就确定过了，所以只取 `logits[:, -1, :]`（形状 `(1, 6400)`）。

> | 场景         | 输入的数据                                     | 到底要干什么？                                               | 为什么取法不同？                                             |
> | :----------- | :--------------------------------------------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
> | **训练阶段** | 用户准备好的整篇现成课文： `"今天 天气 真 好"` | **考试打分、抓抓学习进度**： -  看“今天”时你猜对“天气”了吗？ -  看“天气”时你猜对“真”了吗？ -  看“真”时你猜对“好”了吗？ | 训练为了让模型全面变聪明，**每个位置都得拿出来跟标准答案对一遍、算 Loss 并反向传播**，所以必须处理整句所有位置。 |
> | **推理阶段** | 用户输入的 Prompt： `"今天 天气 真"`           | **续写新故事**： 前面已经定稿盖章，模型唯一的任务就是**往后接一个新字** 。 | 只要生产出接在句尾的这 1 个新字（`"好"`），拼回句尾；前面历史位置的预测全是无意义的过时算式，直接无视丢弃 。 |

   Q54（概念题）`temperature` 的作用是什么？调得很大（比如 10）和调得很小（比如 0.1）分别会让采样结果变成什么样？代码里为什么要先 `logits / temperature` 再去 softmax？

模型输出想象力；很大比较死板，很小则比较随意开放，

  【批改】❌ **方向说反了！** 记牢：
  - **温度大**（如 10）→ logits 被压小、softmax 后分布更平 → **越随机、越有创意**；
  - **温度小**（如 0.1）→ logits 被放大、分布更尖 → **越保守、越接近贪心 argmax**。

  T→0 退化到贪心选最大，T→∞ 退化到均匀随机。`logits/temperature` 是在 softmax 前统一缩放分数，调控「最大概率 vs 其他候选」的对比度。

   **Q55（概念题）**Top-K 和 Top-P（核采样）分别是怎么「截断」的？各自防的是什么问题？两者能同时用吗？

取前k个；后p概率的不要，可以

  【批改】top-k 对 ✅；top-p 表述不准：它是把概率**从大到小累加，只保留「累计概率刚好达到 p」的那一撮头部词**，尾巴全 0——不是「后 p 概率不要」。两者都防「低质量长尾词」，能同时用（常见先 top-k 粗筛、再 top-p 精筛）。

   Q56（概念题）重复惩罚（Repetition Penalty）解决什么问题？它大致是怎么实现的？

忘了

  【批改】❌ 忘了，记牢：重复惩罚解决「**复读机/死循环**」——模型对某些 token 反复输出。做法是统计已生成文本里出现过的 token，对它们的 logits **施加惩罚**（除以 penalty>1 的系数或直接减分），降低被再次选中的概率，逼模型往前推进。

   Q57（流程题）描述 generate 的完整解码循环：从拿到一段 prompt 开始，到生成 `max_new_tokens` 个 token 或遇到 `<eos>`，每一步做了哪几件事（对应笔记里的「7 步接力赛」）？

  （未作答）

  【批改】❌ 空白，记牢 7 步：

①`forward(use_cache=True)` 单步前向（借 KV Cache 只算最新 token）；

②`logits[:, -1, :] / temperature` 取分调温；

③重复惩罚；

④Top-K 截断（留前 K 个，其余 `-inf`）；

⑤Top-P 核采样；

⑥`multinomial(softmax(logits))` 摇出一个 token id；

⑦拼回序列，命中 `<eos>` 或达 `max_new_tokens` 则 break。



   Q58（综合题）训练：整句一次喂进去，一次算出所有位置的 loss；推理：逐 token 喂、循环采样生成。为什么同一个模型能两种用法共存？它们的联系和区别分别是什么？

因为模型处理训练，推理的流程不同；

  【批改】❌ 太简略、没答到点。联系：**完全同一个模型、同一份权重、同一个 forward**，本质都是「next-token 预测」，一个在「学」、一个在「用」。

区别：训练有 labels，一次前向算所有位置 logits、错位后一次交叉熵反传（并行求梯度）；

推理没答案，逐 token 取最后位置、调温采样、拼回循环（串行求采样）。能共存是因为 Decoder-Only 自回归模型「在任意前缀下预测下一个词」的训练目标，恰好就是推理「用前缀续写下一个词」这件事。

> Logits 就是模型给候选词打出的“未经处理的原始毛分（未归一化得分）”

---

  👇 先停在这里，自己答完再往下看答案。

---

参考答案

  Q41

  `start_pos` 算的是「**已经缓存了多少个历史 token**」，也就是新 token 的**绝对位置起点**。

  `past_key_values` 是 8 层 KV 的列表；`past_key_values[0]` 取**第 0 层**缓存，它是个元组 `(K, V)`，`[0]` 再取其中的 **K 张量**，形状 `(B, L, kv_heads, head_dim)`；`.shape[1]` 就是序列长度维 `L`，即已缓存 token 数。

  `if ... else 0`：第一轮（Prefill）缓存还是空的（`past_key_values[0]` 为 `None`），此时 `start_pos = 0`，代表「一切从位置 0 开始」。

  Q42

  因为 RoPE 给每个 token 烙的是**绝对位置的角度**。有 KV Cache 后，新 token 在整个序列里的绝对位置不是 0，而是 `start_pos`（前面已经躺着一串历史 token）。`freqs_cos/sin` 是按绝对位置 `0..32767` 预排好的大表，所以必须切 `[start_pos : start_pos+seq_len]`，才能取到「当前这批 token 真正所处位置」的角度。

  漏掉偏移、每次从 0 切，新 token 会被错误地当成「位置 0」来旋转，位置信息全错，RoPE 点积里「相对距离」这一层就乱套了（历史 token 在 cache 里用的是它们的真实绝对位置角度，对不上）。

  Q43

  Dropout 是正则化手段：训练时以概率 p 随机把一部分 768 维特征置 0，逼模型不依赖单个特征、防止过拟合。推理时必须关闭（`model.eval()` 时 Dropout 自动失效），只做前向、不做随机丢弃，否则输出会带随机扰动。所以两者的行为不一样。

  Q44

  - `hidden_states`：Final RMSNorm 之后的主干特征，交给顶层的 `lm_head` 投影成 logits。
  - `presents`：这 8 层各自新算出来的 K/V 组成的列表，作为下一轮推理的 `past_key_values` 再喂回来。
  - `aux_loss`：MoE 的负载均衡损失；Dense 版（`use_moe=False`）里它是 0（或 `None`），不起作用。之所以还返回，是为了**统一接口**——训练主流程无论 MoE 与否都从 forward 里拿一个 aux_loss 加进总 loss，Dense 版自动忽略即可。

  Q45

  `zip` 把「第 i 层 Block」和「第 i 层的缓存 `past_kv`」**一一对应配对**送入。这体现 KV Cache 是**每层各存各的**：层与层之间不共享。不同层的权重学到的语义空间完全不同（浅层管语法搭配、深层管逻辑推理），第 i 层只能读第 i 层自己的历史 K/V，把别的层的向量塞给它它是「看不懂」的。层数若和 cache 份数对不上，说明 cache 结构错位了。

  Q46

  五步，形状按 `(B, L)` → `(B, L, 768)` 的主线：

  1. **算 `start_pos`**：从第 0 层 K 的 `shape[1]` 读出已缓存长度（Prefill 为 0）。
  2. **词嵌入**：`embed_tokens` 查表 `(B, L)` → `(B, L, 768)`，再过 `dropout`。
  3. **切 RoPE**：`freqs_cos/sin[start_pos : start_pos+seq_len]` 取出当前批位置的角度表。
  4. **逐层循环**：`for layer, past_kv in zip(...)`，每层产出新 `present` 收集进 `presents` 列表，主干 `hidden_states` 一路保持 `(B, L, 768)`。
  5. **Final RMSNorm**：`self.norm(hidden_states)`，然后返回 `hidden_states, presents, aux_loss`。

  Q47

| 项目 | Prefill 阶段 | Decode 阶段 |
|---|---|---|
| `input_ids` 形状 | `(1, L)`，整段 prompt | `(1, 1)`，单个新 token |
| `start_pos` 取值 | 0 | 上一轮缓存的长度 |
| `past_key_value` 是什么 | `None`（空 cache） | 上一轮的 `presents` |
| 单个 Block 内 K/V 拼接前后长度 | 0 → L | L_old → L_old+1 |
| 单次计算量 | 一次算 L 个 token，注意力约 O(L²) | 只算 1 个 token，注意力约 O(L) |

  核心差异：Prefill 是「从头把整段 prompt 一次性编码」，Decode 是「借助 cache，每次只算新出的那 1 个 token，其余历史直接用缓存的 K/V」。

  Q48

  Pre-Norm 只归一化「进入子层的那一份」，而残差相加回到主干上的值**是不再被归一化的**——每层都在往主干上「+ 增量」，8 层累加起来数值会逐渐放大。Final RMSNorm 就是把这根主干在出厂（喂给 `lm_head`）之前，最后再压回稳定尺度，否则 logits 的数值范围会漂、softmax/交叉熵都可能不稳。一句话：Pre-Norm 保障「层间梯度稳定」，Final Norm 保障「输出尺度规整」，两者职责不同。

  Q49

  好处：cos/sin 表在初始化时一次性算到 `max_position_embeddings`（32768），前向每步只需做一次 **O(1) 的切片**，避免每一层、每一步都重复做三角运算，省时又省内存带宽。

  配合：KV Cache 让序列的绝对位置「单调递增」，新 token 的绝对位置就是 `start_pos`；既然是预先排好的、按绝对位置索引的表，只要切片区间 `[start_pos, start_pos+seq_len]` 对齐，就天然拿到了正确的角度，历史部分完全不用重算，二者在「绝对位置递增」这点上严丝合缝。

  Q50

  因为模型在位置 i 输出的 `logits[i]` 预测的是「第 i+1 个 token」——自回归的 next-token 预测。所以要拿「位置 0..L-2 的预测」去对「位置 1..L-1 的真实标签」：

  - `x = logits[..., :-1, :]`：去掉**最后一个位置**的预测（它后面没有字，没有对应答案）。
  - `y = labels[..., 1:]`：去掉**第一个**位置的标签（它是被预测的第一个，不是「预测者」）。

  如果直接对齐（logits 对 labels），等于让每个位置拿「预测自己」去和「自己」比，整体错位一位，模型会学到「复述当前词」而不是「预测下一个词」，任务定义直接被破坏。

  Q51

  `ignore_index=-100` 让交叉熵**跳过标签等于 -100 的那些位置**：不算它们的 loss，也不回传它们的梯度。`labels` 里的 -100 通常是 **padding 补齐的位置**（`<pad>` 占位符），或用户指定「这部分不训练」的位置。这些是填充/噪声而非真实文本，拿它们算 loss 会污染模型。

  Q52

  `cross_entropy` 期望输入是 `(N, C)` 的 logits 和 `(N,)` 的标签。`reshape(-1, 6400)` / `reshape(-1)` 把 `(B, L-1, 6400)` 和 `(B, L-1)` 拉平成 `(B*(L-1), 6400)` 和 `(B*(L-1),)`，意思是「把每句话的每个位置都当成一个独立样本」，所有位置一起贡献总 loss。不拉平成二维当然也能「手写循环逐个位置算」，但 reshape 后只需一次向量化的 `cross_entropy` 调用，高效且简洁。

  Q53

  推理是「已经看完整个 prompt / 已生成序列，只要预测下一个词」。**最后一个位置**的 logits 恰好就是「看到了前面所有 token 之后，下一个 token 是什么」的分数（因果注意让它能看到所有前文）。前面位置的「下一个词」在生成时早就确定过了，不再需要。所以只取 `logits[:, -1, :]`（形状 `(1, 6400)`），训练时才需要所有位置的 logits 去算 loss。

  Q54

  temperature 控制采样概率分布的「平缓程度」。`logits/temperature` 再 softmax：

  - **温度大**（分母大）：logits 被压小，softmax 后分布更平滑 → 越随机、越有「创造性」。
  - **温度小**（分母小）：logits 被放大，分布更尖锐 → 越接近 argmax、越保守确定。T→0 退化到贪心，T→∞ 退化到均匀随机。

  除以 temperature 本质上是在 softmax 前统一缩放分数，从而间接调控「最大概率 vs 其他候选」的对比度。

  Q55

  - **Top-K**：只保留分数最高的前 K 个 token，其余全部置 `-inf`（softmax 后概率清零）。防的是「大量低频冷门词」在采样时被偶然抽中。
  - **Top-P（核采样）**：把概率从大到小累加，只保留「累计概率刚好达到 p」的那一撮头部词，尾巴全 0。动态截断长尾，能根据分布实际形状自适应候选集大小。

  两者防的都是「低质量长尾词」，可以同时用——常见做法是**先 Top-K 粗筛，再 Top-P 精筛**。

  Q56

  解决「复读机 / 死循环」：模型有时会在生成中对某些 token 或短语反复输出。做法是统计已生成文本里出现过的 token，对它们对应的 logits **施加惩罚**（除以一个 `penalty > 1` 的系数，或直接减分），降低它们被再次选中的概率，逼模型往前推进而不是原地打转。

  Q57

  对应笔记 7 步：

  1. **单步前向**：`forward(..., use_cache=True)`，借助 KV Cache 只算最新 token。
  2. **取出打分并调温**：`logits[:, -1, :] / temperature`。
  3. **重复惩罚**：对已出现过的 token 降分。
  4. **Top-K 截断**：只留分数最高的 K 个，其余 `-inf`。
  5. **Top-P 核采样**：保留累计概率达 p 的头部词。
  6. **采样**：`multinomial(softmax(logits))` 摇出一个 token id。
  7. **拼接与退出**：把新 token 拼回序列末尾，若命中 `<eos>` 或达到 `max_new_tokens` 则 `break`。

  Q58

  **联系**：完全同一个模型、同一份权重、同一个 forward，本质都是「next-token 预测」，差别只在「学」和「用」。

  **区别**：
  - 训练有标准答案 `labels`，一次前向算出所有位置 logits，错位后一次交叉熵得总 loss 反传——重点是「并行、求梯度」。
  - 推理没有答案，靠模型自己逐词生成：每次只取最后位置、调温采样、把结果拼回、循环——重点是「串行、求采样」。

  两者能共存，正是 Decoder-Only 自回归模型的精妙之处：训练目标「在任意前缀下预测下一个词」恰好与推理「用前缀续写下一个词」是同一件事，所以学会「预测下一个词」，就自然拥有了「生成能力」。训练走 `labels` 分支（全序列并行），推理走 `generate` 分支（逐 token 串行 + KV Cache 复用），互不冲突、复用同一套前向逻辑。
