# %% [markdown]
# # 第 5 課 Lab：從零寫出迷你 GPT
#
# 搭配講義 `lecture.pdf`。建議在 Colab 選 **T4 GPU**，第 7 題的訓練會快很多（CPU 約需數分鐘）。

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

import math, re, time, torch
import torch.nn.functional as F
from torch import nn
_ = torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# %% [markdown]
# ## 第 1 題：「平均過去」的三種寫法
# `X` 是 `(T=5, C=3)`。請用三種方法算出「位置 t 的輸出 = X[0..t] 的平均」，確認結果相同：
# 1. Python 迴圈
# 2. 下三角矩陣（每列歸一化）@ X
# 3. 分數全 0 → 未來位置填 -inf → softmax → @ X

# %%
T, C = 5, 3
X = torch.randn(T, C)
# >>> TODO(1)
#LAB out1 = ...
#LAB out2 = ...
#LAB out3 = ...
out1 = torch.stack([X[:t + 1].mean(0) for t in range(T)])
W = torch.tril(torch.ones(T, T))
W = W / W.sum(dim=1, keepdim=True)
out2 = W @ X
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
out3 = torch.softmax(torch.zeros(T, T).masked_fill(mask, float("-inf")), dim=-1) @ X
# <<<
assert torch.allclose(out1, out2) and torch.allclose(out2, out3)
print(W)
print("第 1 題 OK")

# %% [markdown]
# ## 第 2 題：手寫單頭因果 attention
# 完成 `causal_attention(q, k, v)`，輸入 shape 都是 `(..., T, d)`（前面可以有任意批次維）：
# $$\mathrm{softmax}\!\left(\frac{QK^\mathsf{T}}{\sqrt d} + M\right)V$$
# 寫完跟 PyTorch 的 `F.scaled_dot_product_attention(..., is_causal=True)` 比對（MiniMind 第 126 行用的就是它）。

# %%
def causal_attention(q, k, v):
    T, d = q.shape[-2:]                     # 前面有幾維批次都可以
    # >>> TODO(2)
    #LAB scores = ...
    #LAB ...
    #LAB return ...
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)                    # (B, T, T)
    mask = torch.triu(torch.ones(T, T, device=q.device), diagonal=1).bool()
    scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v                            # (B, T, d)
    # <<<

q, k, v = torch.randn(3, 2, 6, 16).unbind(0)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
assert torch.allclose(causal_attention(q, k, v), ref, atol=1e-5)
print("第 2 題 OK：跟 PyTorch 內建的 scaled_dot_product_attention結果相同")

# %% [markdown]
# ## 第 3 題：真的沒有偷看未來嗎？
# 把輸入的**最後一個位置**改成別的值，前面所有位置的輸出應該完全不變。請寫程式驗證。
# 再把遮罩拿掉（改用 `is_causal=False`）看看會怎樣。

# %%
q, k, v = torch.randn(3, 1, 6, 16).unbind(0)
out_a = causal_attention(q, k, v)
q2, k2, v2 = q.clone(), k.clone(), v.clone()
# >>> TODO(3): 只改最後一個位置
#LAB ...
q2[:, -1] = torch.randn(16); k2[:, -1] = torch.randn(16); v2[:, -1] = torch.randn(16)
# <<<
out_b = causal_attention(q2, k2, v2)
print("前 5 個位置變了嗎？", not torch.allclose(out_a[:, :-1], out_b[:, :-1]))
print("最後一個位置變了嗎？", not torch.allclose(out_a[:, -1], out_b[:, -1]))
leak = F.scaled_dot_product_attention(q2, k2, v2) - F.scaled_dot_product_attention(q, k, v)
print("沒有遮罩時，前 5 個位置的最大變化：", leak[:, :-1].abs().max().item())
assert torch.allclose(out_a[:, :-1], out_b[:, :-1])

# %% [markdown]
# ## 第 4 題：為什麼要除以 √d
# 用 d = 96（MiniMind 的 head_dim）的隨機 q、k，比較「有除 √d」與「沒除」時：
# (a) 分數的標準差 (b) softmax 後最大權重的平均值（越接近 1 代表越像 one-hot，越難訓練）。

# %%
d, T = 96, 64
q, k = torch.randn(1000, T, d), torch.randn(1000, T, d)
raw = q @ k.transpose(-2, -1)
# >>> TODO(4)
#LAB scaled = ...
scaled = raw / math.sqrt(d)
# <<<
for name, s in [("沒除 √d", raw), ("有除 √d", scaled)]:
    print(f"{name}：分數標準差 {s.std():6.2f}，softmax 最大權重平均 {torch.softmax(s, -1).max(-1).values.mean():.3f}")

# %% [markdown]
# ## 第 5 題：多頭因果自注意力模組
# 完成 `CausalSelfAttention`：q/k/v 三個 `Linear(C, C)`，拆成 `n_head` 個頭（第 1 課第 6 題），
# 每頭呼叫第 2 題的 `causal_attention`（它已經支援多出來的批次維），合併後過 `o_proj`。

# %%
class CausalSelfAttention(nn.Module):
    def __init__(self, C, n_head):
        super().__init__()
        assert C % n_head == 0
        self.n_head, self.head_dim = n_head, C // n_head
        self.q_proj = nn.Linear(C, C, bias=False)
        self.k_proj = nn.Linear(C, C, bias=False)
        self.v_proj = nn.Linear(C, C, bias=False)
        self.o_proj = nn.Linear(C, C, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        # >>> TODO(5)
        #LAB ...
        split = lambda t: t.view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # (B, h, T, d)
        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        out = causal_attention(q, k, v)                                              # (B, h, T, d)
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.o_proj(out)
        # <<<

attn = CausalSelfAttention(64, 4)
y = attn(torch.randn(2, 10, 64))
assert y.shape == (2, 10, 64)
print("第 5 題 OK")

# %% [markdown]
# ## 第 6 題：組裝迷你 GPT
# 前兩個零件是你在第 1、3 課寫過的 RMSNorm 和 SwiGLU。完成 `Block.forward`（兩條殘差公式）
# 和 `MiniGPT.forward`（embedding + 位置 → N 個 block → norm → lm_head → loss）。

# %%
class RMSNorm(nn.Module):                      # 第 1 課 lab 第 8 題
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(dim))
    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

class SwiGLU(nn.Module):                       # 第 3 課 lab 第 7 題
    def __init__(self, C, hidden):
        super().__init__()
        self.gate = nn.Linear(C, hidden, bias=False)
        self.up = nn.Linear(C, hidden, bias=False)
        self.down = nn.Linear(hidden, C, bias=False)
    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):
    def __init__(self, C, n_head):
        super().__init__()
        self.norm1, self.attn = RMSNorm(C), CausalSelfAttention(C, n_head)
        self.norm2, self.ffn = RMSNorm(C), SwiGLU(C, math.ceil(C * math.pi / 64) * 64)   # 同 MiniMind 第 26 行
    def forward(self, x):
        # >>> TODO(6a): pre-norm + 殘差（對照 MiniMind 第 191–199 行）
        #LAB ...
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
        # <<<

class MiniGPT(nn.Module):
    def __init__(self, V, C=128, n_head=4, n_layer=4, block_size=128):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(V, C)
        self.pos_emb = nn.Embedding(block_size, C)
        self.blocks = nn.ModuleList([Block(C, n_head) for _ in range(n_layer)])
        self.norm = RMSNorm(C)
        self.lm_head = nn.Linear(C, V, bias=False)
        self.tok_emb.weight = self.lm_head.weight             # 權重共享（MiniMind 第 247 行）
        # 初始化：所有權重用 N(0, 0.02)。PyTorch 預設的 nn.Embedding 是 N(0, 1)，
        # 會讓位置向量比字的向量大約 20 倍、把字的資訊蓋掉，訓練會慢非常多（第 7 題後的實驗 5）
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        # >>> TODO(6b)
        #LAB x = ...
        #LAB ...
        #LAB logits = ...
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.norm(x))
        # <<<
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]              # 位置編碼只有 block_size 格，超過就截掉前面
            logits, _ = self(idx_cond)
            probs = torch.softmax(logits[:, -1, :] / temperature, dim=-1)   # temperature：MiniMind 第 273 行
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx

# %% [markdown]
# 先在**極小的資料**上確認模型能「背起來」——這是檢查模型寫對沒有最快的方法：
# 一個寫錯的模型連一句話都背不起來。

# %%
tiny = MiniGPT(V=20, C=32, n_head=2, n_layer=2, block_size=16)
x = torch.randint(0, 20, (1, 16)); y = torch.roll(x, -1, dims=1)
opt = torch.optim.AdamW(tiny.parameters(), lr=3e-3)
for i in range(300):
    _, loss = tiny(x, y); loss.backward(); opt.step(); opt.zero_grad()
print(f"背一句話 300 步後的 loss：{loss.item():.4f}（應該接近 0）")
assert loss.item() < 0.05
print("第 6 題 OK")

# %% [markdown]
# ## 第 7 題：在 MiniMind 的 README 上訓練
# 資料和第 4 課 bigram 完全相同，方便比較 val loss（bigram 最好約 3.9）。

# %%
def load_corpus():
    t = open("README.md", encoding="utf-8").read()
    t = re.sub(r"```.*?```", "", t, flags=re.S)
    lines = [l for l in t.splitlines() if l.strip() and not l.lstrip().startswith(("|", "<", "!", "[", "#"))]
    return "\n".join(lines)

text = load_corpus()
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text])
n = int(0.9 * len(data)); train_data, val_data = data[:n], data[n:]

block_size, batch_size = 64, 32
def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model, iters=20):
    model.eval()
    out = {s: sum(model(*get_batch(s))[1].item() for _ in range(iters)) / iters for s in ["train", "val"]}
    model.train()
    return out

_ = torch.manual_seed(0)
model = MiniGPT(V, C=128, n_head=4, n_layer=4, block_size=block_size).to(device)
print(f"參數量：{sum(p.numel() for p in model.parameters())/1e6:.2f}M")
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
best_val, best_state, t0 = float("inf"), None, time.time()
for step in range(601):
    # >>> TODO(7): 訓練五步驟（加上梯度裁剪，同 MiniMind）
    #LAB ...
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad()
    # <<<
    if step % 50 == 0:
        l = estimate_loss(model)
        if l["val"] < best_val:                      # 只保留驗證集最好的那一版（early stopping）
            best_val = l["val"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"step {step:4d}  train {l['train']:.3f}  val {l['val']:.3f}  ({time.time()-t0:.0f}s)")
model.load_state_dict(best_state)
print(f"最好的 val loss：{best_val:.3f}（bigram 約 3.9）")

# %%
start = torch.tensor([[stoi["模"]]], device=device)
print("".join(itos[i] for i in model.generate(start, 300)[0].tolist()))

# %% [markdown]
# ## 收尾：比一比
# - val loss：bigram 約 3.9 → 迷你 GPT 約 3.2，明顯更低。
# - 你應該也看到了：train loss 一路往下掉，val loss 在兩三百步後就開始回升——**過擬合**。
#   我們的語料只有三萬多字，一個一百萬參數的模型很快就能把它背起來。
#   所以上面只保留 val loss 最好的那一版（early stopping）。MiniMind 的預訓練語料有上億個 token，
#   模型反而是「資料多到學不完」，這個問題就小很多。
# - 生成的文字：從「兩三個字像中文」進步到「整個片語、甚至半句話像 README 的語氣」。
#
# **可以自己玩的實驗**（每個都只改一兩個數字）：
# 1. 把 `n_layer` 改成 1、`n_head` 改成 1，看 val loss 差多少。
# 2. 拿掉 `pos_emb`（只用 `tok_emb`），模型還學得起來嗎？生成的文字有什麼不同？
# 3. 把 `causal_attention` 裡的 `/ math.sqrt(d)` 拿掉，看訓練曲線。
# 4. 把 Block 裡的殘差 `x = x + ...` 改成 `x = ...`，看看會發生什麼。
# 5. 把 `MiniGPT.__init__` 裡的初始化那個 for 迴圈刪掉（改回 PyTorch 預設），比較前 300 步的 val loss。
#
# 做完這一課，第 0 章就結束了。下一步是第 1 階段：讓真正的 MiniMind 跑起來。
