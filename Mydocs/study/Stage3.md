# 阶段 3：预训练（保姆级笔记）

> 文件：`trainer/train_pretrain.py`、`dataset/lm_dataset.py`（`PretrainDataset`）
> 目标：理解预训练 = 无监督 next-token prediction；搞懂数据如何切成固定长样本、`labels` 如何右移一位做 teacher forcing；看懂训练循环（混合精度 / 梯度累积 / warmup / checkpoint）。
> 承上启下：阶段 1 讲了「token id → logits」，阶段 2 讲了「文字 → token id」，这一阶段把两者接起来——**用海量无标注文本，让模型学会「看到前面就猜下一个」**。

---

## 0. 先建立「整体画面」

预训练就是让模型读完一句话，学会**预测下一个 token**。整条流水线可以浓缩成三件事：

```
原始文本 "人工智能改变世界"
   │  ① PretrainDataset 把文本切成固定长度，构造 input_ids 和 labels
   ▼
input_ids : [BOS, 人, 工, 智, ..., 界, EOS, pad, pad, ...]
labels    : [BOS, 人, 工, 智, ..., 界, EOS, -100, -100, ...]   ← 右移一位，pad 处是 -100
   │  ② 模型前向：input_ids → logits（每个位置预测下一个 token 的概率）
   ▼
loss = cross_entropy(logits[:-1], labels[1:], ignore_index=-100)
   │  ③ 反向传播，更新参数，循环
```

一句话定位：**预训练是一个「无监督的下一词预测」任务，它的数据是纯文本（不需要人工标注答案），监督信号就藏在文本自身里——下一个词就是正确答案。**

---

## 1. PretrainDataset：数据是怎么变成样本的

`dataset/lm_dataset.py` 里的 `PretrainDataset` 是整个阶段的起点。核心在 `__getitem__`：

> 它的主要功能是：**将原始文本转换成固定长度的数字张量（`input_ids`），并生成对应的标签（`labels`），同时将为了凑长度而填充的无效占位符（Padding）标记为 `-100`，使它们不参与 Loss 计算 。**

```python
def __getitem__(self, index):
    sample = self.samples[index]
    tokens = self.tokenizer(str(sample['text']), add_special_tokens=False,
                            max_length=self.max_length - 2, truncation=True).input_ids
    tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
    input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
    input_ids = torch.tensor(input_ids, dtype=torch.long)
    labels = input_ids.clone()
    labels[input_ids == self.tokenizer.pad_token_id] = -100
    return input_ids, labels
```

### 1. 文本分词与防溢出截断

```python
sample = self.samples[index]
tokens = self.tokenizer(
    str(sample['text']),
    add_special_tokens=False,
    max_length=self.max_length - 2,
    truncation=True,
).input_ids
```

- **`add_special_tokens=False`**：告诉分词器**不要自动添加**任何特殊符号，后续由我们手动精准拼接 。
- **`max_length = self.max_length - 2`**：假设模型最大支持长度是 512，这里只截取最多 510 个 token。
- **为什么减 2？** 因为要为接下来的 **`[BOS]`（开始符）** 和 **`[EOS]`（结束符）** 留出 2 个坑位 。
- **`truncation=True`**：超长文本直接截断。

### 2. 手动装配起止符

```python
tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
```

- 在句子最开头强行拼接 `bos_token_id`（Beginning of Sequence，告诉模型“一句话开始了”） ；
- 在句子最末尾强行拼接 `eos_token_id`（End of Sequence，告诉模型“这里话说完了，该闭嘴停止生成了”） 。
- 此时 `tokens` 的最大长度刚好恢复为 `self.max_length`。

### 3. 右侧填充对齐（Padding）

```python
input_ids = tokens + [self.tokenizer.pad_token_id] * (
    self.max_length - len(tokens)
)
input_ids = torch.tensor(input_ids, dtype=torch.long)
```

- GPU 要求同一个 Batch 里的所有样本长度完全一致 ；
- 如果当前句子短（例如加上起止符只有 10 个 token，而 `max_length = 512`），就在末尾补齐 $512 - 10 = 502$ 个 `pad_token_id`（通常是 0） ；
- 转换成 64 位整型张量 `torch.long` 。

### 4. 标签生成与 `-100` 掩码

```python
labels = input_ids.clone()
labels[input_ids == self.tokenizer.pad_token_id] = -100
return input_ids, labels
```

- **`labels = input_ids.clone()`**：自回归语言模型中，监督信号就是文本本身（让模型猜自己的下一个字） ；
- **`labels[...] = -100`**：把所有填补的 `pad_token_id` 在标签矩阵中**强制刷成 `-100`** ；
- **为什么必须是 `-100`？**
  因为 PyTorch 的官方损失函数 `torch.nn.functional.cross_entropy` 默认配置了参数 **`ignore_index = -100`** 。当反向传播计算 Loss 时，只要看到标签是 `-100`，GPU 就会**彻底跳过这个位置，不计入损失也不传回梯度**，避免无意义的填充符破坏模型对正常语言的学习 。

> 假设 `self.max_length = 6`，词表中：
> `bos_id = 1`，`eos_id = 2`，`pad_id = 0`。
> 当前样本是 `"你好"`，分词后的 ID 是 `[101, 102]`。
>
> 1. **分词**：`tokens = [101, 102]`（长度为 2，未超标）；
>
> 2. **加前后缀**：`tokens = [1, 101, 102, 2]`（长为 4）；
>
> 3. **补齐 2 个 PAD**：
>
>    ```web-idl
>    input_ids = [ 1,  101,  102,    2,    0,    0 ]
>                 BOS   你    好    EOS   PAD   PAD
>    ```
>
> 4. **生成标签 labels**：
>
>    ```web-idl
>    labels    = [ 1,  101,  102,    2, -100, -100 ]
>    ```
>
> 后续喂给模型后，模型在预测 `"EOS"` 之后的位置时，看到对应标签是 `-100`，就不会因胡乱预测 Padding 而受到 Loss 惩罚，训练专注而纯净 。

### 1.2 labels 右移一位 = teacher forcing（本阶段最核心的一句话）

`PretrainDataset` 返回的 `input_ids` 和 `labels` 现在是**一模一样、位置对齐**的两条序列。那「右移」发生在那哪？——发生在 `model_minimind.py` 的 `forward` 里（阶段 1 已经埋下了伏笔）：

```python
x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
```

- `logits[..., :-1, :]`：**预测方**，丢掉最后一个位置的 logits（因为最后一个 token 后面没有「正确答案」可预测）。
- `labels[..., 1:]`：**答案方**，丢掉第一个位置的 label（因为没有更早的 token 来预测第一个位置）。

两者对齐后，含义就是：**用第 i 个 token 之前的所有 token，去预测第 i+1 个 token**。这就是 teacher forcing——训练时「正确答案」是喂进去的（而不是用模型自己上一步的预测），所以训练又快又稳。

一个具体映射（来自 `myfile/verify_loss.py` 的思路）：

```web-idl
input_ids = [101, 205, 308, 412, 520]      # 我 爱 写 代 码
                │    │    │    │
                ▼    ▼    ▼    ▼
预测关系：  看[101] → 猜205    看[101,205] → 猜308   看[101,205,308] → 猜412  看[101,205,308,412] → 猜520
```

**每向后挪一个 token，模型就看到多一个词，然后猜下一个。** 这就是「自回归语言模型」学到的最本质的能力。

---

## 2. train_pretrain.py 训练循环逐段解读

训练脚本的结构和阶段 5/6 几乎相同（都是「init → 循环 → save」），这套骨架会反复用到，务必吃透。

### 2.1 全局流程（`__main__`）

```python
init_distributed_mode()                                    # ① 判断是否 DDP，取 local_rank
lm_config = MiniMindConfig(hidden_size, num_layers, use_moe)  # ② 建 config
model, tokenizer = init_model(lm_config, from_weight)      # ③ 建模型（from_weight='none' 从头训）
train_ds = PretrainDataset(data_path, tokenizer, max_length)  # ④ 建数据集
optimizer = optim.AdamW(model.parameters(), lr)            # ⑤ 优化器
scaler = torch.cuda.amp.GradScaler(enabled=(dtype=='float16'))  # ⑥ 混合精度
for epoch in range(epochs):
    train_epoch(epoch, loader, iters)                      # ⑦ 训练
```

① `init_distributed_mode()`：分布式初始化与硬件绑定

- **作用**：检查当前是单卡训练还是多卡分布式数据并行（DDP, Distributed Data Parallel） 。
- **内部细节**：
  - 如果通过 `torchrun` 启动，环境变量里会自动带有 `LOCAL_RANK`、`RANK`、`WORLD_SIZE` ；
  - 调用 `dist.init_process_group(backend='nccl')` 启动多卡通信通道，并执行 `torch.cuda.set_device(local_rank)` 绑定对应的物理 GPU 。

② `lm_config = MiniMindConfig(...)`：装配模型图纸

- **作用**：定义神经网络的静态尺寸与拓扑结构超参数 。
- **关键参数**：
  - `hidden_size`：特征隐藏维度（如 768） ；
  - `num_layers`：堆叠的 Block 层数（如 8） ；
  - `use_moe`：是否启用混合专家稀疏激活架构 。

③ `model, tokenizer = init_model(lm_config, from_weight)`：实例化实体

- **作用**：
  - **加载分词器**：拿到负责把文本切块成数字的 `tokenizer` ；
  - **创建模型对象**：根据刚才的 `lm_config` 在内存中生成 `MiniMindForCausalLM` 神经网络 ；
  - **初始化权重**：如果 `from_weight='none'`，表示这是**从零开始预训练（Pretrain from scratch）**，模型内部所有矩阵全部按照高斯分布随机初始化，此时模型一无所知 ；如果传了现成的 `.pth` 路径，则加载检查点断点续训 。

④ `train_ds = PretrainDataset(data_path, tokenizer, max_length)`：原材料加工厂

- **作用**：
  - 读取无标注的纯文本语料库（如小说、维基百科、预训练清洗文本） ；
  - 内部利用前面学过的 `__getitem__`，将长文本分词、补齐起止符 `[BOS]/[EOS]`、Pad 填充对齐，并将填充部分的 label 刷成 `-100` 。

⑤ `optimizer = optim.AdamW(model.parameters(), lr)`：智能调参教练

- **作用**：选用在大语言模型中最经典的优化器 **AdamW**（带权重衰减解耦的自适应矩估计） 。
- **职责**：每一轮反向传播拿到各参数的梯度后，根据一阶动量（方向惯性）和二阶动量（自适应步长），平稳微调模型内部的几千万个权重参数，让 Loss 逐渐降低 。

⑥ `scaler = torch.cuda.amp.GradScaler(...)`：混合精度防下溢盾牌

- **作用**：配置 **AMP（Automatic Mixed Precision，自动混合精度）** 的梯度缩放器。
- **为什么需要它？**
  - 如果使用 `float16`（半精度）训练，可以节省一半显存并大幅提升 Tensor Core 计算速度；
  - 但 FP16 的动态范围极窄（最小有效正数约为 $6 \times 10^{-5}$），反向传播时很多极小的梯度（如 $10^{-7}$）会**直接下溢变成 0**，导致模型无法更新；
  - `GradScaler` 会在反向传播前先将 Loss 放大几千倍（把小梯度拉进 FP16 的安全区），等反向传播算完后，再除以同样的倍数还原真实梯度，既享受了 FP16 的飞快速度，又避免了精度崩溃。

⑦ `for epoch in range(epochs): train_epoch(...)`：正式开机炼丹

- **作用**：开始多轮迭代训练循环 。
- **每个 Epoch 的流水线**：
  - 把 `train_ds` 送进 `DataLoader`，批量吐出 `(input_ids, labels)` ；
  - 前向传播出 `logits`，错位计算交叉熵损失 `Loss` ；
  - `scaler.scale(loss).backward()` 反向传播算出梯度 ；
  - 梯度裁剪防梯度爆炸，`scaler.step(optimizer)` 更新模型权重；
  - 保存 Checkpoint 权重文件，供日后推理使用 。

### 2.2 单个 step（`train_epoch` 内层）

```python
lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)  # ① 动态学习率
for param_group in optimizer.param_groups: param_group['lr'] = lr

with autocast_ctx:                                          # ② 混合精度前向
    res = model(input_ids, labels=labels)
    loss = res.loss + res.aux_loss
    loss = loss / args.accumulation_steps                   # ③ 梯度累积：loss 先除累积步数

scaler.scale(loss).backward()                               # ④ 反向（放大后的 loss）

if step % args.accumulation_steps == 0:                     # ⑤ 每攒够 accumulation_steps 步才真正更新
    scaler.unscale_(optimizer)                              # ⑥ 还原真实梯度
    clip_grad_norm_(model.parameters(), grad_clip)          # ⑦ 梯度裁剪
    scaler.step(optimizer)                                  # ⑧ 更新权重
    scaler.update()                                         # ⑨ 更新 scale 因子
    optimizer.zero_grad(set_to_none=True)                   # ⑩ 清空梯度
```

关键概念逐个讲：

① `lr = get_lr(...)` 与更新优化器：动态学习率调度

```python
lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
for param_group in optimizer.param_groups:
  param_group['lr'] = lr
```

- **全局进度计算**：`epoch * iters + step` 是当前总共跑了多少步，`args.epochs * iters` 是总训练步数。
- **动态曲线**：`get_lr` 通常采用 **Warmup + Cosine Decay（余弦衰减）** 策略。前期通过预热线性拉升学习率，后期按余弦函数平滑降低到接近 0，确保模型在训练尾期收敛平稳。
- **就地生效**：将计算出的最新 `lr` 注入优化器的参数组中，当前步即刻生效。

② `with autocast_ctx:`：自动混合精度前向计算

```python
with autocast_ctx:
  res = model(input_ids, labels=labels)
  loss = res.loss + res.aux_loss
```

- **低精度加速**：在上下文管理器中，PyTorch 会自动将矩阵乘法（Linear、Attention）转为 `float16` 或 `bfloat16` 计算，显存减半、计算翻倍。
- **`res.loss`**：主干语言模型的自回归交叉熵损失（Next-token prediction loss） 。
- **`res.aux_loss`（MoE 辅助损失）**：如果启用了 MoE（混合专家），路由网络可能会出现“旱的旱死，涝的涝死”——即所有 Token 都扎堆丢给一两个明星专家，其他专家摸鱼 。`aux_loss`（负载均衡损失）会惩罚这种不均匀分配，迫使各专家分工协作 。

③ `loss = loss / args.accumulation_steps`：梯度累积平摊

- **数学本质**：PyTorch 中调用 `backward()` 时，新计算出的梯度是**直接累加（`+=`）**到参数的 `.grad` 属性上的 。
- **为什么要除以步数？**
  假设累积步数为 8，若不除以 8，连加 8 次后梯度总量就放大了 8 倍，相当于把有效学习率放大了 8 倍导致震荡甚至 NaN；预先除以 8，累加 8 次后的总梯度刚好等于这 8 个 Batch 的平均梯度，完美等价于**大 Batch Size** 的效果 。

④ `scaler.scale(loss).backward()`：放大损失防下溢

- **半精度反向痛点**：在 FP16 下，极小的反向传播梯度（如 $10^{-7}$）会低于半精度下限，直接变成 0（下溢失效） 。
- **放大处理**：`scaler.scale(loss)` 将 Loss 乘上一个动态缩放因子（例如 65536），让求导算出来的梯度同步等比例放大，安全落在 FP16 的表达区间内 。

⑤ `if step % args.accumulation_steps == 0:`：更新触发器

- 当累积的物理 Mini-batch 攒满设定数量（如 8 个）时，才正式执行一次模型权重的微调与梯度清空 。

⑥ `scaler.unscale_(optimizer)`：还原真实梯度

- **关键细节**：第 ④ 步算出来的 `.grad` 是被放大了 65536 倍的“膨胀梯度” 。
- 此处调用 `unscale_` 立即将梯度除以缩放因子，**就地还原成真实的原始梯度** 。这是后面能正确执行“梯度裁剪”的**绝对前提** 。

⑦ `clip_grad_norm_(model.parameters(), grad_clip)`：防梯度爆炸

- **作用**：计算所有参数梯度的全局 L2 范数（模长） 。
- 如果总模长超过设定的阈值 `grad_clip`（通常设为 1.0），就将所有梯度按比例整体缩小到 1.0，防止某一步步子迈得太大扯坏权重导致梯度爆炸 。
- *注：正因为第 ⑥ 步已经 unscale 还原了真实尺度，这里的裁剪阈值 `grad_clip` 才有物理意义 。*

⑧ `scaler.step(optimizer)`：安全更新权重

- 内部会先检查梯度中是否存在 `Inf`（无穷大）或 `NaN`（非数值） ：
  - **如果正常**：调用 `optimizer.step()` 更新模型权重 ；
  - **如果检测到溢出**：本步**放弃更新参数**，丢弃脏梯度，保护模型不崩盘 。

⑨ `scaler.update()`：动态自适应缩放因子

- 根据第 ⑧ 步是否有溢出，调整下一次的 scale 倍数 ：
  - 若连续多步没有溢出，尝试把 scale 因子调大（例如翻倍）；
  - 若刚才发生了溢出，立刻调小 scale 因子（例如减半），以适应新的数据分布 。

⑩ `optimizer.zero_grad(set_to_none=True)`：清空历史梯度

- 把累积了一个完整周期的梯度清空，准备开始下一次累积 。
- **`set_to_none=True` 的妙处**：将 `.grad` 直接设为 `None`，而不是在显存里填 0。这既省去了一次全量显存内存写零操作（提升吞吐），又可以让下次反向传播时直接分配显存，性能更优。

### 2.3 混合精度（AMP）为什么快

`autocast` 让矩阵乘用 **bf16/fp16**（快、省显存），但梯度累积和优化器状态用 **fp32**（稳、精度高）。`GradScaler` 解决 fp16 的一个坑：fp16 能表示的数很小，梯度一乘就可能**下溢成 0**，所以 `scaler` 先把 loss **放大**（scale），反向后再 `unscale_` 还原。

细节点很关键：`scaler.enabled=(dtype=='float16')` —— **只有 fp16 需要 GradScaler，bf16 因为指数范围大，天然防下溢，直接用 `nullcontext()` 不缩放了**（所以默认 bfloat16 时 scaler 其实是「空操作」）。

### 2.4 梯度累积：小显存跑大 batch

`batch_size=32` 但显存只放得下 4 条怎么办？把 32 拆成 8 次各 4 条：

- 每次 forward + backward，但**只累积梯度不更新**；
- 每攒满 `accumulation_steps=8` 次，再一次性 `optimizer.step()`。

效果等价于 batch_size=32，但显存峰值只有 4 条的量。代码里 `loss = loss / accumulation_steps` 就是**把 loss 平均到每一步**，否则 8 次累加的梯度会放大 8 倍。

> 注意：`scaler.scale(loss).backward()` 后没有立刻 `step`，而是等 `step % accumulation_steps == 0`。因为 GradScaler 要保证「scale 因子在累积期间不变」，等真正更新时再 unscale。

### 2.5 学习率 warmup（cosine 调度）

```python
def get_lr(current_step, total_steps, lr):
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * current_step / total_steps)))
```

这是一个 **cosine（余弦退火）调度**，不是线性 warmup，但效果类似：

- 训练刚开始（`current_step` 小），$\cos \approx 1$，lr ≈ `lr * (0.1 + 0.45*2)` = `lr * 1.0`——哦不，这里要算一下：
  - `current_step=0` 时，`cos(0)=1`，lr = `lr*(0.1 + 0.45*2)` = `lr*1.0`（满血）。
  - 中间 `current_step=total_steps/2`，`cos(π/2)=0`，lr = `lr*0.55`。
  - 末尾 `current_step=total_steps`，`cos(π)=-1`，lr = `lr*0.1`。

所以整体是「**从头开始就在最高 lr 附近，随训练平滑衰减到 1/10**」。前面 0.1 是下限，0.45 是震荡幅度。cosine 衰减能比固定 lr 收敛到更优的极小值。

> 之所以默认值学习率给到 `5e-4`（比 SFT 的 `1e-5` 大 50 倍），是因为预训练从随机初始化开始，需要大步子快速建立语言能力。

### 2.6 checkpoint 保存

```python
if step % save_interval == 0 and is_main_process():
    state_dict = raw_model.state_dict()
    torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)   # 存半精度权重
    lm_checkpoint(..., model=model, optimizer=optimizer, scaler=scaler, ...)  # 存完整续训状态
```

两个文件分工：
- **权重文件**（`pretrain_768.pth`）：只存模型参数（half 半精度节省 2 倍磁盘），用于加载推理/下阶段训练。
- **resume 文件**（`..._resume.pth`）：额外存 `optimizer`、`scaler`、`epoch`、`step`，用于**断点续训**——训练中断了能无缝接着训，而不是从头再来。

`is_main_process()` 保证多卡时只有 rank0 保存，避免多卡重复写文件。

---

## 3. 动手：小规模跑几步看 loss 下降

预训练是重活，完整跑动辄数小时。这里给一个「验证训练循环能跑通」的最小实验（思路参考 `myfile/verify_loss.py`）：

```python
import torch
from torch import optim
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

config = MiniMindConfig(num_hidden_layers=2, hidden_size=256,
                        intermediate_size=512, vocab_size=6400)
model = MiniMindForCausalLM(config).train()
opt = optim.AdamW(model.parameters(), lr=5e-4)

# 造一批假数据：随机 token id 序列
input_ids = torch.randint(0, 6400, (4, 64))
labels = input_ids.clone()

for step in range(20):
    opt.zero_grad()
    loss = model(input_ids=input_ids, labels=labels).loss
    loss.backward()
    opt.step()
    print(step, loss.item())
```

预期现象：loss 会从接近 `ln(6400) ≈ 8.76`（随机猜的交叉熵上限）开始，**逐步下降**——说明模型确实开始「记住」这些序列了（注意：假数据是随机的，loss 下降属于对随机序列的过拟合，这里只为验证训练循环无 bug）。

真正训练要看的是：**loss 曲线稳中有降，不出现 NaN 或突刺**（突刺 → 调大 grad_clip 或降 lr）。

```
(minimind) D:\project\Myminimind>python myfile\pretrain.py
0 8.807283401489258
1 8.070713996887207
2 7.487611293792725
3 6.9634809494018555
4 6.540002346038818
5 6.156292915344238
6 5.8089776039123535
7 5.495661735534668
8 5.208517551422119
9 4.942575931549072
10 4.695383548736572
11 4.464367866516113
12 4.244654178619385
13 4.035242557525635
14 3.8387393951416016
15 3.6510140895843506
16 3.471055269241333
17 3.2981836795806885
18 3.131432056427002
19 2.971479654312134
```

---

## 4. 检验标准与面试自测

**检验标准**：能解释「预训练阶段模型到底在学什么」，以及 labels 与 input 的 shift 关系。

「给定前面的一串 token，下一个 token 最可能是什么」

**自测题**：

1. 预训练的监督信号从哪来？需要人工标注吗？ → 来自文本自身（下一个 token 就是答案），是无监督/自监督，不需要标注。
2. labels 和 input_ids 是什么关系？-100 表示什么？ → labels 初始等于 input_ids，pad 位置置 -100（被 cross_entropy 忽略）；右移一位对齐发生在 forward 里 `logits[:-1] （不含最后一个）vs labels[1:]（不含第一个）`。（左闭右开）
3. teacher forcing 指什么？为什么训练能用到它、推理用不到？ → 训练时把「正确答案」作为下一步输入，推理时只能用模型自己的预测。
4. 梯度累积为什么能把 batch_size 等效放大？loss 为什么要除以 accumulation_steps？ → 多次小 batch 累积梯度再统一更新；除以步数防止梯度被放大。
5. fp16 为什么需要 GradScaler，bf16 为什么不需要？ → fp16 动态范围小、梯度易下溢需放大；bf16 指数范围大不缩放下溢，故 scaler 对该精度禁用。

---

> 阶段 3 通关。下一阶段（阶段 4 推理与解码）是「训练完怎么用」——看 `generate` 方法如何逐 token 采样（temperature/top-p/top-k），以及 KV Cache 怎么让生成变快。