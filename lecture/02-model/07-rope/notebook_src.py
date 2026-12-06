# %% [markdown]
# # 第 7 課 Lab：RoPE 旋轉位置編碼
#
# 搭配講義 `lecture.pdf`。CPU 即可。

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
import matplotlib.pyplot as plt
from model.model_minimind import precompute_freqs_cis, apply_rotary_pos_emb, MiniMindConfig
_ = torch.manual_seed(0)

# %% [markdown]
# ## 第 1 題：二維旋轉的內積只跟角度差有關
# 寫出旋轉矩陣 `R(a)`。隨機取二維向量 q、k，驗證 `(R(m·θ) q)·(R(n·θ) k)` 在 (m, n) = (0, 3)、(10, 13)、(500, 503) 時都一樣。

# %%
def R(a):
    # >>> TODO(1)
    #LAB return ...
    a = torch.tensor(a, dtype=torch.float64)
    return torch.stack([torch.stack([torch.cos(a), -torch.sin(a)]), torch.stack([torch.sin(a), torch.cos(a)])])
    # <<<

q, k, theta = torch.randn(2, dtype=torch.float64), torch.randn(2, dtype=torch.float64), 0.3
vals = [((R(m * theta) @ q) @ (R(n * theta) @ k)).item() for m, n in [(0, 3), (10, 13), (500, 503)]]
print(vals)
assert max(vals) - min(vals) < 1e-9
print("第 1 題 OK")

# %% [markdown]
# ## 第 2 題：手寫 cos / sin 表，跟 MiniMind 比對
# 不考慮 YaRN。依講義公式 θ_i = base^(-2i/d) 算出 48 個角速度，做出 `(end, 96)` 的 cos、sin 表
# （記得把 48 欄的表接兩次）。

# %%
def my_freqs(dim=96, end=4096, base=1e6):
    # >>> TODO(2)
    #LAB ...
    theta = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))  # (48,)，寫法與第 63 行相同
    ang = torch.outer(torch.arange(end).float(), theta)             # (end, 48)
    return torch.cat([ang.cos(), ang.cos()], -1), torch.cat([ang.sin(), ang.sin()], -1)
    # <<<

c_ref, s_ref = precompute_freqs_cis(96, 4096, 1e6)
c_my, s_my = my_freqs()
print(c_my.shape)
assert torch.allclose(c_my, c_ref, atol=1e-5) and torch.allclose(s_my, s_ref, atol=1e-5)
print("第 2 題 OK")

# %% [markdown]
# **浮點精度的小陷阱**：如果把 θ 寫成 `base ** (-x)` 而不是 `1.0 / base ** x`，數學上相同，
# 但 float32 的捨入誤差不同。位置 4095 的角度約 4095 弧度，θ 的微小相對誤差乘上四千多，cos 會差到 1e-5～1e-4 的量級。
# 下面實際量一下差多少。

# %%
theta_alt = 1e6 ** (-torch.arange(0, 96, 2).float() / 96)
c_alt = torch.outer(torch.arange(4096).float(), theta_alt).cos()
print("寫法不同造成的最大差異：", (c_alt - c_ref[:, :48]).abs().max().item())

# %% [markdown]
# ## 第 3 題：手寫 rotate_half 與旋轉，跟 MiniMind 比對
# (a) `rotate_half(x)`：把後半取負號放到前面，前半放到後面。
# (b) 用「第 j 維和第 j+48 維是一對、套用二維旋轉矩陣」的寫法**直接**算出旋轉後的向量（不要用 rotate_half），
#     確認和 MiniMind 的 `apply_rotary_pos_emb` 結果相同。

# %%
def rotate_half(x):
    # >>> TODO(3a)
    #LAB return ...
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    # <<<

def rotate_pairs(x, pos, base=1e6):
    # x: (T, 96)；pos: (T,) 每個位置的編號
    d = x.shape[-1]; h = d // 2
    theta = base ** (-torch.arange(0, d, 2).float() / d)
    phi = pos.float()[:, None] * theta[None, :]                       # (T, 48)
    x1, x2 = x[..., :h], x[..., h:]
    # >>> TODO(3b)
    #LAB ...
    return torch.cat([x1 * phi.cos() - x2 * phi.sin(), x2 * phi.cos() + x1 * phi.sin()], dim=-1)
    # <<<

T = 10
x = torch.randn(1, T, 1, 96)                                          # (B, T, heads, head_dim)
ref, _ = apply_rotary_pos_emb(x, x, c_ref[:T], s_ref[:T])
mine = rotate_pairs(x[0, :, 0], torch.arange(T))
assert torch.allclose(rotate_half(torch.arange(4.)), torch.tensor([-2., -3., 0., 1.]))
assert torch.allclose(ref[0, :, 0], mine, atol=1e-5)
print("第 3 題 OK")

# %% [markdown]
# ## 第 4 題：96 維的分數也只跟相對距離有關
# 用 MiniMind 的 `apply_rotary_pos_emb`：把同一組 q、k 分別放在位置 (m, m+7)，m = 0, 50, 3000，
# 算內積，應該都相同。再試一個反例：如果 q 放在 m、k 放在 m+7 但**用不同的距離**（例如 m+8），分數就不同。

# %%
def rope_at(vec, p):
    return apply_rotary_pos_emb(vec, vec, c_ref[p:p + 1], s_ref[p:p + 1])[0]

qv, kv = torch.randn(1, 1, 1, 96), torch.randn(1, 1, 1, 96)
# >>> TODO(4)
#LAB scores = ...
scores = [(rope_at(qv, m) * rope_at(kv, m + 7)).sum().item() for m in [0, 50, 3000]]
# <<<
print("距離 7：", [round(s, 5) for s in scores])
print("距離 8：", round((rope_at(qv, 0) * rope_at(kv, 8)).sum().item(), 5))
assert max(scores) - min(scores) < 1e-3
print("第 4 題 OK")

# %% [markdown]
# ## 第 5 題：48 對的波長
# 波長 = 轉一圈需要幾個 token = 2π / θ_i。算出並畫出 48 對的波長（對數座標）。
# 最快與最慢各是多少？訓練長度 340 落在哪裡？

# %%
theta = 1e6 ** (-torch.arange(0, 96, 2).float() / 96)
# >>> TODO(5)
#LAB wavelength = ...
wavelength = 2 * math.pi / theta
# <<<
print(f"最快 {wavelength[0]:.1f} token，最慢 {wavelength[-1]:.3e} token")
print("波長超過 340 的有幾對：", int((wavelength > 340).sum()))
plt.figure(figsize=(6, 2.8))
plt.semilogy(wavelength.numpy(), "o-", ms=3)
plt.axhline(340, color="r", ls="--", label="pretrain max_seq_len = 340")
plt.xlabel("pair index i"); plt.ylabel("wavelength (tokens)"); plt.legend(); plt.show()

# %% [markdown]
# **想一想**：波長超過 340 的那些對，在預訓練時連一圈都沒轉完。推理時輸入變長，它們就會轉到沒見過的角度——這就是 YaRN 要處理的問題。

# %% [markdown]
# ## 第 6 題：YaRN 的 low / high
# 依第 70–71 行：`inv_dim(b) = d·ln(orig_max / (b·2π)) / (2·ln base)`，
# `low = floor(inv_dim(beta_fast))`、`high = ceil(inv_dim(beta_slow))`。
# 用 MiniMind 的設定（orig_max=2048、factor=16、beta_fast=32、beta_slow=1）算出 low、high，
# 再從 MiniMind 開啟 YaRN 後的 cos 表反推每一對的角速度，驗證：前 low+1 對不變、第 high 對以後變成原本的 1/16。

# %%
d, base, orig, factor = 96, 1e6, 2048, 16
# >>> TODO(6)
#LAB low = ...
#LAB high = ...
inv_dim = lambda b: d * math.log(orig / (b * 2 * math.pi)) / (2 * math.log(base))
low = max(math.floor(inv_dim(32)), 0)
high = min(math.ceil(inv_dim(1)), d // 2 - 1)
# <<<
print("low =", low, " high =", high)

cfg = MiniMindConfig(inference_rope_scaling=True)
c_yarn, s_yarn = precompute_freqs_cis(96, 32768, cfg.rope_theta, cfg.rope_scaling)
# 位置 1 的角度 = 角速度。用 atan2(sin, cos) 而不是 acos(cos)：角度極小時 cos 在 float32 裡會被捨入成 1，acos 會得到 0
theta_yarn = torch.atan2(s_yarn[1, :48], c_yarn[1, :48])
ratio = theta_yarn / theta
print("縮放比例（前 12 對）：", [round(r, 3) for r in ratio[:12].tolist()])
print("縮放比例（最後 3 對）：", [round(r, 4) for r in ratio[-3:].tolist()])
assert (low, high) == (8, 21)
assert torch.allclose(ratio[:low + 1], torch.ones(low + 1), atol=1e-4)
assert torch.allclose(ratio[high:], torch.full((48 - high,), 1 / factor), rtol=1e-3)
print("第 6 題 OK")
