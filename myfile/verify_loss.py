from pathlib import Path
import sys

# 1. 自动定位项目根目录，避免 ModuleNotFoundError
sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

# 2. 初始化一个微型 MiniMind 模型
config = MiniMindConfig(
    num_hidden_layers=2,  # 2层快速验证
    hidden_size=256,
    intermediate_size=512,
    vocab_size=6400,
)
model = MiniMindForCausalLM(config)
model.eval()  # 评测模式

# 3. 构造模拟样本：假设这是一句话被分词后的 5 个 Token ID
# 语义模拟：[101: "我", 205: "爱", 308: "写", 412: "代", 520: "码"]
input_ids = torch.tensor([[101, 205, 308, 412, 520]], dtype=torch.long)
labels = input_ids.clone()  # 自回归语言模型中，标准的真实标签就是 input_ids 本身

print("=" * 60)
print(f"原始 input_ids 形状: {input_ids.shape} | 内容: {input_ids.tolist()}")
print(f"原始 labels    形状: {labels.shape}    | 内容: {labels.tolist()}")
print("=" * 60)

# 4. 方式一：直接喂给模型自带的 forward（内部自动完成错位算 Loss）
with torch.no_grad():
  outputs = model(input_ids=input_ids, labels=labels)
  print(f"【模型内置计算】Loss 值: {outputs.loss.item():.4f}")

# 5. 方式二：手动手撕错位切片，透视 `:-1` 与 `1:` 的物理对齐过程
with torch.no_grad():
  logits = outputs.logits  # (1, 5, 6400)

  # ★★★ 关键错位切片 ★★★
  # x: 预测方，去掉最后一个位置（因为第 5 个位置后面没字了，不用它来考评）
  shift_logits = logits[..., :-1, :].contiguous()  # (1, 4, 6400)

  # y: 答案方，去掉第一个位置（因为没有东西预测第 1 个字，它作为开局 Prompt 题目）
  shift_labels = labels[..., 1:].contiguous()  # (1, 4)

  print("\n" + "=" * 20 + " 手动错位对齐映射展示 " + "=" * 20)
  for i in range(shift_labels.shape[1]):
    context = input_ids[0, : i + 1].tolist()
    target = shift_labels[0, i].item()
    print(
        f"第 {i+1} 题: 看完前文 {context} (对应 logits[0, {i}, :]) "
        f"──▶ 预测的目标是: {target}"
    )

  # 6. 计算展平后的交叉熵损失
  manual_loss = F.cross_entropy(
      shift_logits.view(-1, 6400), shift_labels.view(-1), ignore_index=-100
  )
  print("=" * 60)
  print(f"【手动切片计算】Loss 值: {manual_loss.item():.4f}")
  print(
      f"两者是否完全一致: {torch.isclose(outputs.loss, manual_loss).item()}"
  )