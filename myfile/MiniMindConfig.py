from pathlib import Path
import sys

# 将项目根目录 (D:\project\Myminimind) 自动追加到 Python 模块查找路径中
sys.path.append(str(Path(__file__).resolve().parent.parent))

import math
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM



def count_parameters(config: MiniMindConfig, tag: str):
  # 实例化模型
  model = MiniMindForCausalLM(config)

  # 计算参数总量（numel 遍历所有参数张量）
  total_params = sum(p.numel() for p in model.parameters())

  # 统计可训练参数（排除不可训练权重）
  trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

  # 估算 FP16/BF16 精度下的权重显存占用 (每个参数 2 Bytes)
  vram_mb = total_params * 2 / (1024**2)

  print(f"{'='*25} {tag} {'='*25}")
  print(
      f"层数 (layers): {config.num_hidden_layers} | 隐藏维度 (hidden):"
      f" {config.hidden_size} | FFN中间维:"
      f" {config.intermediate_size}"
  )
  print(f"总参数量       : {total_params:,} ({total_params / 1e6:.2f} M)")
  print(f"BF16 权重显存  : {vram_mb:.2f} MB")
  print()


if __name__ == "__main__":
  # 1. 官方默认配置 (基准：8 层, 768 维)
  cfg_default = MiniMindConfig(
      num_hidden_layers=8,
      hidden_size=768,
      intermediate_size=2432,
      num_attention_heads=8,
      num_key_value_heads=4,
      vocab_size=6400,
  )
  count_parameters(cfg_default, "1. MiniMind-3 默认基准配置")

  # 2. 改「网络深度」：把层数从 8 砍到 2 (极速浅层版)
  cfg_shallow = MiniMindConfig(
      num_hidden_layers=2,  # 8 -> 2
      hidden_size=768,
      intermediate_size=2432,
      num_attention_heads=8,
      num_key_value_heads=4,
      vocab_size=6400,
  )
  count_parameters(cfg_shallow, "2. 浅层版 (层数 8 -> 2)")

  # 3. 改「网络宽度」：把隐藏维度从 768 缩减到 256 (微型瘦身版)
  # 注意：hidden_size 变小时，中间维度和头数需要按比例调整对齐
  cfg_slim = MiniMindConfig(
      num_hidden_layers=8,
      hidden_size=256,  # 768 -> 256
      intermediate_size=int(math.ceil(256 * math.pi / 64) * 64),  # 832
      num_attention_heads=4,  # 8 -> 4 (每头 64 维)
      num_key_value_heads=2,  # 4 -> 2 (GQA 保持 2:1)
      vocab_size=6400,
  )
  count_parameters(cfg_slim, "3. 瘦身版 (维度 768 -> 256)")