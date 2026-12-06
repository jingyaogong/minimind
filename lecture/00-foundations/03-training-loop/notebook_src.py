# %% [markdown]
# # 第 3 課 Lab：nn.Module 與訓練迴圈
#
# 搭配講義 `lecture.pdf`。第 2、7 題會用到 MiniMind 的原始碼，Colab 上會自動下載。

# %%
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.exists("/content/minimind"):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/shihjimmy/minimind", "/content/minimind"], check=True)
    os.chdir("/content/minimind")
else:
    d = os.path.abspath(".")
    while not os.path.exists(os.path.join(d, "model", "model_minimind.py")):
        if d == os.path.dirname(d): raise RuntimeError("找不到 minimind 根目錄：請在 repo 裡開啟這個 notebook")
        d = os.path.dirname(d)
    os.chdir(d)
sys.path.insert(0, os.getcwd())
import warnings; warnings.filterwarnings("ignore")

import math, torch
import torch.nn.functional as F
from torch import nn
import matplotlib.pyplot as plt
_ = torch.manual_seed(0)

# %% [markdown]
# ## 第 1 題：手刻一個 Linear
# 寫一個 `MyLinear(nn.Module)`：權重 `weight` shape 為 `(out, in)`、偏移 `bias` shape 為 `(out,)`，
# 都用 `nn.Parameter` 包起來，`forward` 計算 $xW^\mathsf{T} + b$。
# 然後把 `nn.Linear` 的權重複製進來，確認兩者輸出一樣。

# %%
class MyLinear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        # >>> TODO(1a)
        #LAB self.weight = ...
        #LAB self.bias = ...
        self.weight = nn.Parameter(torch.randn(d_out, d_in) * 0.02)
        self.bias = nn.Parameter(torch.zeros(d_out))
        # <<<

    def forward(self, x):
        # >>> TODO(1b)
        #LAB return ...
        return x @ self.weight.T + self.bias
        # <<<

mine, ref = MyLinear(8, 3), nn.Linear(8, 3)
with torch.no_grad():
    mine.weight.copy_(ref.weight)
    mine.bias.copy_(ref.bias)
x = torch.randn(2, 5, 8)
assert mine(x).shape == (2, 5, 3)
assert torch.allclose(mine(x), ref(x), atol=1e-6)
print([n for n, _ in mine.named_parameters()])
print("第 1 題 OK")

# %% [markdown]
# ## 第 2 題：親手算 MiniMind 的參數量
# 不准用 `model.parameters()`，只用設定值（hidden=768、8 層、vocab=6400、kv 頭數 4、head_dim=96、intermediate=2432），
# 依講義算出：(a) 一層 attention 的四個投影 (b) 一層 FFN (c) 一層的兩個 RMSNorm + q_norm/k_norm
# (d) 詞表 embedding（`lm_head` 跟 embedding 共用權重，不重複算）(e) 最後的 norm。加總後要等於真正的參數量。

# %%
H, L_, V, KV, HD, I = 768, 8, 6400, 4, 96, 2432
# >>> TODO(2)
#LAB attn = ...
#LAB ffn = ...
#LAB norms = ...
#LAB embed = ...
#LAB final_norm = ...
attn = H * H + H * (KV * HD) * 2 + H * H        # q, k, v, o
ffn = 3 * H * I                                  # gate, up, down
norms = 2 * H + 2 * HD                           # input/post norm + q_norm/k_norm
embed = V * H
final_norm = H
# <<<
my_total = L_ * (attn + ffn + norms) + embed + final_norm

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
real = sum(p.numel() for p in MiniMindForCausalLM(MiniMindConfig()).parameters())
print(f"你算的：{my_total:,}  實際：{real:,}")
print(f"其中 FFN 佔 {L_ * ffn / real:.0%}、attention 佔 {L_ * attn / real:.0%}、embedding 佔 {embed / real:.0%}")
assert my_total == real
print("第 2 題 OK")

# %% [markdown]
# ## 第 3 題：線性疊線性，還是線性
# `two = nn.Sequential(nn.Linear(4, 16, bias=False), nn.Linear(16, 3, bias=False))`。
# 找出**一個** `(3, 4)` 的矩陣 `W`，使得 `x @ W.T` 跟 `two(x)` 完全相同。

# %%
two = nn.Sequential(nn.Linear(4, 16, bias=False), nn.Linear(16, 3, bias=False))
# >>> TODO(3): 提示：(x W1^T) W2^T = x (W2 W1)^T
#LAB W = ...
W = two[1].weight @ two[0].weight
# <<<
x = torch.randn(10, 4)
assert torch.allclose(x @ W.T, two(x), atol=1e-5)
print("第 3 題 OK：兩層線性 = 一層線性")

# %% [markdown]
# ## 第 4 題：寫一個 MLP，擬合非線性曲線
# 目標函數 $y = \sin(2x) + 0.3x$。寫一個 `MLP(nn.Module)`：`Linear(1, 64) → SiLU → Linear(64, 64) → SiLU → Linear(64, 1)`。
# 用 `Dataset` + `DataLoader` + `AdamW` 寫出完整的訓練五步驟。

# %%
from torch.utils.data import Dataset, DataLoader

class CurveDataset(Dataset):
    def __init__(self, n=2000):
        self.x = torch.rand(n, 1) * 6 - 3
        self.y = torch.sin(2 * self.x) + 0.3 * self.x + 0.05 * torch.randn(n, 1)
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        return self.x[i], self.y[i]

class MLP(nn.Module):
    # >>> TODO(4a)
    #LAB def __init__(self):
    #LAB     ...
    #LAB def forward(self, x):
    #LAB     ...
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
    def forward(self, x):
        return self.net(x)
    # <<<

def train(model, optimizer, epochs=30):
    loader = DataLoader(CurveDataset(), batch_size=64, shuffle=True)
    hist = []
    for epoch in range(epochs):
        for xb, yb in loader:
            # >>> TODO(4b): 訓練五步驟
            #LAB ...
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            # <<<
            hist.append(loss.item())
    return hist

_ = torch.manual_seed(0)
model = MLP()
hist_adamw = train(model, torch.optim.AdamW(model.parameters(), lr=3e-3))
print("最後 loss：", sum(hist_adamw[-50:]) / 50)

xs = torch.linspace(-3, 3, 200).unsqueeze(1)
with torch.no_grad():
    plt.figure(figsize=(5, 2.8))
    plt.plot(xs, torch.sin(2 * xs) + 0.3 * xs, label="target", lw=3, alpha=0.4)
    plt.plot(xs, model(xs), label="MLP")
    plt.legend(); plt.show()
assert sum(hist_adamw[-50:]) / 50 < 0.02
print("第 4 題 OK")

# %% [markdown]
# ## 第 5 題：SGD vs AdamW
# 用同樣的模型初始值，改用 `torch.optim.SGD(lr=3e-3)` 訓練，把兩條 loss 曲線畫在一起。

# %%
_ = torch.manual_seed(0)
model_sgd = MLP()
# >>> TODO(5)
#LAB hist_sgd = ...
hist_sgd = train(model_sgd, torch.optim.SGD(model_sgd.parameters(), lr=3e-3))
# <<<
smooth = lambda h: [sum(h[i:i + 50]) / 50 for i in range(0, len(h) - 50, 10)]
plt.figure(figsize=(5, 2.8))
plt.plot(smooth(hist_adamw), label="AdamW"); plt.plot(smooth(hist_sgd), label="SGD")
plt.yscale("log"); plt.legend(); plt.xlabel("step / 10"); plt.show()

# %% [markdown]
# ## 第 6 題：存檔與讀檔
# 把第 4 題訓練好的 `model` 用 `state_dict` 存成 `mlp.pth`，再建一個**全新**的 `MLP()` 讀回來，確認兩者輸出一樣。
# 順便印出 `state_dict` 的 key，對照講義。

# %%
# >>> TODO(6)
#LAB ...
torch.save(model.state_dict(), "/tmp/mlp.pth")
model2 = MLP()
model2.load_state_dict(torch.load("/tmp/mlp.pth"))
# <<<
print(list(model2.state_dict().keys()))
assert torch.allclose(model(xs), model2(xs))
print("第 6 題 OK")

# %% [markdown]
# ## 第 7 題：手寫 SwiGLU，跟 MiniMind 的 FeedForward 比對
# 公式：`down( silu(gate(x)) * up(x) )`。用 `F.silu` 和三個權重矩陣直接算（不要呼叫 MiniMind 的 forward），
# 跟 `FeedForward` 的輸出比對。

# %%
from model.model_minimind import FeedForward
ff = FeedForward(MiniMindConfig())
x = torch.randn(2, 10, 768)
Wg, Wu, Wd = ff.gate_proj.weight, ff.up_proj.weight, ff.down_proj.weight
print("gate", tuple(Wg.shape), "up", tuple(Wu.shape), "down", tuple(Wd.shape))
# >>> TODO(7)
#LAB mine = ...
mine = (F.silu(x @ Wg.T) * (x @ Wu.T)) @ Wd.T
# <<<
assert torch.allclose(mine, ff(x), atol=1e-5)
print("第 7 題 OK：你手寫的 SwiGLU 和 MiniMind 一樣")
