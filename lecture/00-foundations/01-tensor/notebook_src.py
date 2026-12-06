# %% [markdown]
# # 第 1 課 Lab：Tensor 張量
#
# 搭配講義 `lecture.pdf`。每一題先**自己預測答案**（寫在註解裡），再執行驗證。
# 有 `assert` 的格子，執行後沒報錯就代表答對。
#
# 在 Colab 上：執行階段 → 變更執行階段類型 → 選 T4 GPU（這一課用 CPU 也可以）。

# %%
# 環境設定：Colab 上會自動下載 MiniMind（第 8 題需要），本機則自動找到 repo 根目錄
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

import torch
_ = torch.manual_seed(0)
print("PyTorch", torch.__version__, "| CUDA 可用：", torch.cuda.is_available())

# %% [markdown]
# ## 第 1 題：三個屬性
# 建立一個 shape 為 `(2, 3, 4)`、內容為標準常態亂數的 tensor `t`，印出它的 shape、dtype、device，
# 再建立一個跟它一樣 shape 但全是 0 的 tensor `z`（用 `zeros_like`）。

# %%
# >>> TODO(1)
#LAB t = ...
#LAB z = ...
t = torch.randn(2, 3, 4)
z = torch.zeros_like(t)
# <<<
print(t.shape, t.dtype, t.device)
assert t.shape == (2, 3, 4) and z.shape == t.shape and z.abs().sum() == 0
print("第 1 題 OK")

# %% [markdown]
# ## 第 2 題：逐元素 vs 矩陣乘法
# 先**用紙筆**算出 `x * y` 和 `x @ y`，填進 `ans_mul`、`ans_matmul`，再讓程式驗證。

# %%
x = torch.tensor([[1., 2.], [3., 4.]])
y = torch.tensor([[0., 1.], [1., 0.]])
# >>> TODO(2): 用紙筆算，不要直接寫 x * y
#LAB ans_mul = torch.tensor([[..., ...], [..., ...]])
#LAB ans_matmul = torch.tensor([[..., ...], [..., ...]])
ans_mul = torch.tensor([[0., 2.], [3., 0.]])
ans_matmul = torch.tensor([[2., 1.], [4., 3.]])
# <<<
assert torch.equal(ans_mul, x * y), "逐元素乘法算錯了"
assert torch.equal(ans_matmul, x @ y), "矩陣乘法算錯了（提示：y 會把 x 的兩欄對調）"
print("第 2 題 OK")

# %% [markdown]
# ## 第 3 題：預測矩陣乘法的 shape
# `torch.randn(8, 16, 64) @ torch.randn(64, 32)` 的 shape 是多少？先填答案再驗證。
# 想一想：8 這一維為什麼不用管？

# %%
# >>> TODO(3)
#LAB ans3 = (..., ..., ...)
ans3 = (8, 16, 32)   # 只有最後兩維做矩陣乘法，(16,64)@(64,32)→(16,32)，8 當批次照抄
# <<<
assert (torch.randn(8, 16, 64) @ torch.randn(64, 32)).shape == ans3
print("第 3 題 OK")

# %% [markdown]
# ## 第 4 題：為什麼乘不起來？
# `A @ B` 會報錯。執行看看錯誤訊息，然後只改一個地方讓它能乘，結果 shape 要是 `(3, 3)`。

# %%
A = torch.randn(3, 4)
B = torch.randn(3, 4)
try:
    A @ B
except RuntimeError as e:
    print("錯誤：", e)

# >>> TODO(4): 提示：把 B 轉置。 (3,4) @ (4,3) = ?
#LAB C = ...
C = A @ B.T        # B.T 等同 B.transpose(0, 1)，shape (4, 3)
# <<<
assert C.shape == (3, 3)
print("第 4 題 OK")

# %% [markdown]
# ## 第 5 題：keepdim 與廣播
# `h` 代表 2 句話、每句 5 個 token、每個 token 8 維。
# 請把**每個 token 的向量**都減去它自己的平均值（也就是讓每個 token 的 8 個數平均為 0）。
# 先試試看不加 `keepdim=True` 會發生什麼事。

# %%
h = torch.randn(2, 5, 8)
# >>> TODO(5)
#LAB h_centered = ...
h_centered = h - h.mean(dim=-1, keepdim=True)   # (2,5,8) - (2,5,1) → 廣播
# <<<
assert h_centered.shape == (2, 5, 8)
assert torch.allclose(h_centered.mean(-1), torch.zeros(2, 5), atol=1e-6)
print("第 5 題 OK")

# %% [markdown]
# ## 第 6 題：多頭拆分（Attention 的核心 shape 操作）
# `x` 是 `(B=2, T=5, C=512)`。要拆成 8 個頭、每頭 64 維，並把「頭」這一維移到 T 前面，
# 得到 `(2, 8, 5, 64)`；然後再**合併回去**，必須跟原本的 `x` 完全相同。
#
# 對照講義第 6 節的 MiniMind 第 114、124、132 行。

# %%
x = torch.randn(2, 5, 512)
B, T, C = x.shape
n_head, head_dim = 8, 64
# >>> TODO(6a): 拆：view 成 (B, T, n_head, head_dim)，再 transpose 成 (B, n_head, T, head_dim)
#LAB heads = ...
heads = x.view(B, T, n_head, head_dim).transpose(1, 2)
# <<<
assert heads.shape == (2, 8, 5, 64)

# >>> TODO(6b): 合：transpose 回來，再變回 (B, T, C)。用 view 試試看會怎樣？
#LAB merged = ...
merged = heads.transpose(1, 2).reshape(B, T, C)   # transpose 後不連續，要用 reshape
# <<<
assert torch.equal(merged, x)
print("第 6 題 OK")

# %% [markdown]
# **思考**：第 2 個頭（`heads[:, 2]`）拿到的是原本 `x` 的哪一段特徵？寫一行程式驗證你的猜測。

# %%
# >>> TODO(6c)
#LAB ...
print(torch.equal(heads[:, 2], x[:, :, 128:192]))   # 第 2 頭 = 第 128~191 維
# <<<

# %% [markdown]
# ## 第 7 題：索引與遮罩
# (a) `logits` 是模型的輸出 `(B=2, T=6, vocab=10)`。取出**每句話最後一個位置**的分數，shape 應為 `(2, 10)`，
# 並找出每句話分數最高的 token 編號（`argmax`）。
#
# (b) 把 `ids` 裡等於 0（padding）的位置，在 `labels` 中改成 -100。

# %%
logits = torch.randn(2, 6, 10)
# >>> TODO(7a)
#LAB last = ...
#LAB next_token = ...
last = logits[:, -1, :]
next_token = last.argmax(dim=-1)
# <<<
assert last.shape == (2, 10) and next_token.shape == (2,)
print("下一個 token：", next_token)

ids = torch.tensor([[1, 523, 87, 2, 0, 0], [1, 9, 33, 41, 77, 2]])
labels = ids.clone()
# >>> TODO(7b)
#LAB ...
labels[ids == 0] = -100
# <<<
assert labels.tolist() == [[1, 523, 87, 2, -100, -100], [1, 9, 33, 41, 77, 2]]
print("第 7 題 OK")

# %% [markdown]
# ## 第 8 題：從零手寫 RMSNorm，和 MiniMind 比對
#
# 公式（對每個 token 的向量 x）：
# $$\mathrm{RMSNorm}(x) = w \odot \frac{x}{\sqrt{\mathrm{mean}(x^2) + \epsilon}}$$
#
# 不准用 `torch.nn` 裡現成的 norm，只能用本課學到的運算。

# %%
def my_rmsnorm(x, w, eps=1e-6):
    # >>> TODO(8)
    #LAB ...
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return w * (x / rms)
    # <<<

from model.model_minimind import RMSNorm
ref = RMSNorm(768, eps=1e-6)
with torch.no_grad():
    ref.weight.copy_(torch.randn(768))   # 給權重一些隨機值，比對才有意義

x = torch.randn(2, 10, 768) * 5
out_mine = my_rmsnorm(x, ref.weight.detach())
out_ref = ref(x).detach()
print("最大誤差：", (out_mine - out_ref).abs().max().item())
assert torch.allclose(out_mine, out_ref, atol=1e-5)
print("第 8 題 OK：你的 RMSNorm 和 MiniMind 的一模一樣！")

# %% [markdown]
# **觀察**：RMSNorm 之前和之後，每個 token 向量的均方根各是多少？（把權重設回全 1 再看更清楚）

# %%
x = torch.randn(2, 10, 768) * 5
y = my_rmsnorm(x, torch.ones(768))
print("之前：", x.pow(2).mean(-1).sqrt()[0, :4])
print("之後：", y.pow(2).mean(-1).sqrt()[0, :4])

# %% [markdown]
# ## 加碼：看一眼真正的 MiniMind
# 建立一個預設設定的 MiniMind（隨機初始化、還沒訓練），列出參數。
# 對照講義第 1 節的表格。

# %%
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
model = MiniMindForCausalLM(MiniMindConfig())
total = sum(p.numel() for p in model.parameters())
print(f"總參數量：{total/1e6:.1f}M")
for name, p in list(model.named_parameters())[:12]:
    print(f"{name:45s} {str(tuple(p.shape)):>14s} {p.dtype}")
