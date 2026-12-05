# 阶段 6：LoRA 与知识蒸馏（保姆级笔记）

> 文件：`model/model_lora.py`、`trainer/train_lora.py`、`trainer/train_distillation.py`
> 目标：理解 LoRA 的 `W = W0 + BA` 低秩分解；理解蒸馏用 KL 散度让教师指导学生的 loss 构成。
> 定位：这是两个「让训练/部署更省」的技术——LoRA 省「训练成本」，蒸馏省「模型体积」。

---

## 0. 先建立「整体画面」

- **LoRA（Low-Rank Adaptation）**：冻结大模型的全部参数，只在旁边挂上「小矩阵」，只训练这一小撮参数，效果逼近全参微调，但显存/算力省 90%+。
- **知识蒸馏（Knowledge Distillation）**：用一个大模型（教师 teacher）输出「软标签」，让一个小模型（学生 student）模仿——学生不只看标准答案，还看老师「对每个词的概率分布」。

```
LoRA：   冻结的 W0（大）  +  可训练的 B·A（小）  =  有效权重
蒸馏：   教师模型 logits ──(KL散度)──▶ 学生模型 logits
```

---

## 1. LoRA：W = W0 + BA

### 1.1 核心公式

一个线性层的原始计算是 `y = W0 · x`（`W0` 形状 `in × out`）。LoRA 假设微调产生的权重变化 ΔW 是**低秩**的，可以用两个小矩阵的乘积近似：

```
W = W0 + ΔW = W0 + B · A
   └ 冻结 768×768      └ A: 768×rank (r=16)   B: rank×768
```

- A 把输入降到 rank 维（如 16），B 再升回 out 维。
- 参数量对比：全参 `768×768 ≈ 59万`，LoRA 只有 `768×16 + 16×768 ≈ 2.4万`，**省 96%**。
- 训练时只更新 A、B，W0 冻结不动；推理时把 BA 加回 W0 即可（`merge_lora`），**不增加任何推理延迟**。

### 1.2 代码实现（model_lora.py）

```python
class LoRA(nn.Module):
    def __init__(self, in_features, out_features, rank):
        self.A = nn.Linear(in_features, rank, bias=False)   # 降维
        self.B = nn.Linear(rank, out_features, bias=False)  # 升维
        self.A.weight.data.normal_(mean=0.0, std=0.02)      # A 高斯初始化
        self.B.weight.data.zero_()                          # B 全 0 初始化
    def forward(self, x):
        return self.B(self.A(x))                            # B(A(x)) = (BA)x
```

**两个初始化的用意（关键）**：

- `A` 随机初始化 → 提供初始多样性；
- `B` 全 0 初始化 → **一开始 `B·A = 0`，模型输出 = 原始 `W0·x`，完全等价于没加 LoRA**。

这样避免了「一上来就引入随机扰动破坏预训练权重」。训练从「干净的原点」出发，逐步学出 ΔW。

### 1.3 挂载到模型（apply_lora）

```python
def apply_lora(model, rank=16):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.in_features == module.out_features:
            lora = LoRA(module.in_features, module.out_features, rank=rank).to(model.device)
            setattr(module, "lora", lora)
            original_forward = module.forward
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                return layer1(x) + layer2(x)                 # W0·x + B·A·x
            module.forward = forward_with_lora
```

注意 `module.in_features == module.out_features` 这个筛选——只对**方阵**（q/k/v/o 投影、embedding 等 in==out 的层）挂 LoRA，而那些形状不等的投影（如 FFN 的升维/降维）不挂。这是 MiniMind 的简化选择：方阵层才是注意力主干，挂上去性价比最高。

```python
original_forward = module.forward
def forward_with_lora(x, layer1=original_forward, layer2=lora):
    return layer1(x) + layer2(x)

module.forward = forward_with_lora
```

先保存原来的 `forward`，再用新函数替换它。以后调用这个线性层时，就会同时走原分支和 LoRA 分支，并把结果相加。`layer1=original_forward, layer2=lora` 还把**本轮循环对应的层**保存为默认参数，避免遍历结束后所有新函数都误用最后一个层。

### 1.4 训练时冻结 + 合并（train_lora.py + merge_lora）

`train_lora.py` 里：

```python
apply_lora(model)
for name, param in model.named_parameters():
    if 'lora' in name:
        param.requires_grad = True    # 只有 LoRA 参数可训练
    else:
        param.requires_grad = False   # 冻结主模型
optimizer = optim.AdamW(lora_params, lr=args.learning_rate)  # 优化器只管 LoRA 参数
```

`merge_lora` 把训练好的 BA 加回 W0，得到合并后的全量权重：

```python
state_dict[f'{name}.weight'] += (module.lora.B.weight.data @ module.lora.A.weight.data)
```

合并后就是一个普通模型，可直接部署（`serve_openai_api.py` 里也支持 `--lora_weight` 加载）。

---

## 2. 知识蒸馏：让学生「抄」老师的概率分布

### 2.1 思路：软标签比硬标签更有信息量

一个「猫」的图片/文本，标准答案（硬标签）是 `[0, 0, 1, 0, 0]`。但教师模型输出的软概率可能是 `[0.01, 0.02, 0.85, 0.10, 0.02]`——**「猫」和「豹子」（0.10）长得像这个信息，硬标签里丢了，软标签保留了下来**。蒸馏就是让学生学这个「丰富的概率分布」，能学得更快、泛化更好。

### 2.2 蒸馏 loss（train_distillation.py）

```python
def distillation_loss(student_logits, teacher_logits, temperature=1.0):
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()  # 教师软标签
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')
    return (temperature ** 2) * kl
```

这是标准的 **KL 散度蒸馏**：

- **temperature 的作用**：把 logits 缩小（除以 T）后 softmax，分布更「平」，让那些次高概率的类别也暴露出来（软标签更「软」）。T=1.5~2 常用。
- **KL 散度**衡量两个分布的差异：`KL(P_teacher ‖ P_student)`，越小说明学生越像老师。
- **乘以 T²**：这是蒸馏里的标准修正项，因为温度缩放后梯度的尺度变了，乘 T² 补偿回来。

### 2.3 总 loss = CE + 蒸馏

```python
ce_loss = F.cross_entropy(student_logits, shift_labels, ignore_index=-100)   # ① 硬标签损失
distill_loss = distillation_loss(student_logits_masked, teacher_logits_masked, temperature)  # ② 蒸馏损失
loss = alpha * ce_loss + (1 - alpha) * distill_loss    # ③ 加权
```

`alpha`（默认 0.5）决定两部分的权重：

- `ce_loss`：学生直接对齐「标准答案」（硬标签，防止学生只顾模仿老师而跑偏）。
- `distill_loss`：学生对齐「老师的判断」（软标签，传递概率细节）。

注意代码里 `loss_mask = (labels[..., 1:] != -100).float()` 又把前面 SFT 学的「只算 answer 部分」用上了——蒸馏也只对 answer 区算 KL，prompt 区不参与。

### 2.4 教师模型怎么来的

```python
teacher_model, _ = init_model(lm_config_teacher, args.from_teacher_weight, device=args.device)
teacher_model.eval()
teacher_model.requires_grad_(False)      # 教师完全冻结，只推理
```

典型场景（脚本注释里写的）：**用 MoE 大模型蒸馏出 Dense 小模型**（`teacher_use_moe=1, student_use_moe=0`），或大 hidden_size 蒸馏小 hidden_size。老师只负责「出答案给分数」，反传不会更新它。

---

## 3. LoRA vs 蒸馏：什么时候用哪个

| 维度 | LoRA | 蒸馏 |
|---|---|---|
| 目标 | 在**同一个模型**上高效微调 | 把知识**迁移到更小的模型** |
| 模型体积变化 | 不变（合并后） | 变小（学生更轻） |
| 训练成本 | 省（只训 4% 参数） | 相对高（要跑两个模型） |
| 典型用途 | 医疗/垂直领域微调、多任务适配 | 大模型压成小模型上手机 |

两者不冲突，可以叠加：先蒸馏出一个好学生，再用 LoRA 在特定任务上高效微调它。

---

## 4. 检验标准与面试自测

**检验标准**：能解释 LoRA 的 `W = W0 + BA` 分解，以及蒸馏 loss 的构成。

SFT微调，W = W0 + ΔW ，loRA认为这个可以分解成B*A的形式，B A是两个比较小的矩阵，总参数量少于原来

蒸餾loss = 学习标签+学习老师

LoRA 冻结 W0，用低秩的 BA 学习权重增量，以减少可训练参数；

蒸馏 loss 通常由学生对真实标签的交叉熵，加上学生模仿老师输出分布的损失组成。



**自测题**：

1. LoRA 的可训练参数量是怎么算的？为什么能省那么多？ → 两个低秩矩阵 A(r×in→rank)、B(rank→out)；全参 in×out，LoRA 是 rank×(in+out)，rank 远小于 in/out。
2. B 矩阵为什么要初始化为 0？ → 让 B·A=0，初始时等价于原始模型，不破坏预训练权重。
3. 蒸馏里的 temperature 起什么作用？为什么还要乘 T²？ → 缩小 logits 让 softmax 分布更平（软标签更软）；T² 补偿温度缩放后的梯度尺度。
4. KL 散度在这里度量什么？ → 度量学生分布与教师分布之间的差异。
5. 蒸馏 total loss 由哪两部分组成？分别约束什么？ → alpha·CE（硬标签对齐）+ (1-alpha)·KL（软标签模仿）。

---

> 阶段 6 通关。下一阶段（阶段 7 强化学习对齐）进入进阶区：用「奖励信号」而不是「标准答案」来优化模型，让模型的回答从「像人话」进化到「让人满意」。