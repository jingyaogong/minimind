
from pathlib import Path
import sys

# 将项目根目录 (D:\project\Myminimind) 自动追加到 Python 模块查找路径中
sys.path.append(str(Path(__file__).resolve().parent.parent))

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