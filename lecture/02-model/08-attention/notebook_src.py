# %% [markdown]
# # 第 8 課 Lab：Attention 全解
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
import torch.nn.functional as F
from model.model_minimind import (MiniMindConfig, MiniMindForCausalLM, Attention, RMSNorm,
                                  repeat_kv, precompute_freqs_cis, apply_rotary_pos_emb)
_ = torch.manual_seed(0)
cfg = MiniMindConfig()

# %% [markdown]
# ## 第 1 題：手寫 repeat_kv
# 輸入 `(B, T, n_kv, d)`，輸出 `(B, T, n_kv * n_rep, d)`，頭的順序要是 `[kv0, kv0, kv1, kv1, ...]`。
# 寫完跟 MiniMind 的版本比對，並驗證「第 h 個 Q 頭用第 h // 2 組 K/V」。

# %%
def my_repeat_kv(x, n_rep):
    # >>> TODO(1)
    #LAB return ...
    return x.repeat_interleave(n_rep, dim=2)
    # <<<

x = torch.randn(2, 5, 4, 96)
assert torch.equal(my_repeat_kv(x, 2), repeat_kv(x, 2))
y = repeat_kv(x, 2)
assert all(torch.equal(y[:, :, h], x[:, :, h // 2]) for h in range(8))
print("第 1 題 OK")

# %% [markdown]
# ## 第 2 題：MHA / GQA / MQA 的代價
# 用 MiniMind 的尺寸（hidden 768、head_dim 96、8 層、8 個 Q 頭），算出 KV 頭數為 8、4、1 時：
# (a) 全模型 W_K + W_V 的參數量 (b) 每個 token 的 KV cache（float16，bytes）。
# 再用實際建出來的 MiniMind 驗證 GQA 那一欄的參數量。

# %%
H, D, L = 768, 96, 8
for n_kv in [8, 4, 1]:
    # >>> TODO(2)
    #LAB kv_params = ...
    #LAB cache_bytes = ...
    kv_params = L * 2 * H * (n_kv * D)
    cache_bytes = 2 * L * n_kv * D * 2
    # <<<
    print(f"KV 頭數 {n_kv}：W_K+W_V {kv_params/1e6:.2f}M 參數，KV cache {cache_bytes/1024:.0f} KB/token")
model = MiniMindForCausalLM(cfg)
real = sum(p.numel() for n, p in model.named_parameters() if "k_proj" in n or "v_proj" in n)
print("實際 MiniMind：", real)
assert real == L * 2 * H * (4 * D)

# %% [markdown]
# ## 第 3 題：用 MiniMind 的權重，手寫完整的 attention forward
# 從一個 `Attention` 模組取出 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`q_norm`、`k_norm`，
# **不呼叫 `attn(...)`**，依講義第 6.1 節的順序自己算一遍（view → QK-Norm → RoPE → repeat_kv → 因果 attention → 合併 → o_proj），
# 結果要跟模組的輸出相同。

# %%
attn = Attention(cfg).eval()
T = 12
cos, sin = precompute_freqs_cis(cfg.head_dim, 64, cfg.rope_theta)
cos, sin = cos[:T], sin[:T]
h = torch.randn(2, T, 768)

with torch.no_grad():
    ref, _ = attn(h, (cos, sin))
    # >>> TODO(3)
    #LAB ...
    B = h.shape[0]
    q = attn.q_proj(h).view(B, T, 8, 96)
    k = attn.k_proj(h).view(B, T, 4, 96)
    v = attn.v_proj(h).view(B, T, 4, 96)
    q, k = attn.q_norm(q), attn.k_norm(k)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    q, k, v = q.transpose(1, 2), repeat_kv(k, 2).transpose(1, 2), repeat_kv(v, 2).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(96)
    scores = scores.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    out = (scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, 768)
    mine = attn.o_proj(out)
    # <<<
print("最大差異：", (mine - ref).abs().max().item())
assert torch.allclose(mine, ref, atol=1e-5)
print("第 3 題 OK")

# %% [markdown]
# ## 第 4 題：兩條路徑等價
# 把 `attn.flash` 設成 False 強制走手寫路徑（第 128–131 行），比較與 SDPA 捷徑的輸出。

# %%
with torch.no_grad():
    attn.flash = True
    out_flash, _ = attn(h, (cos, sin))
    # >>> TODO(4)
    #LAB ...
    attn.flash = False
    out_manual, _ = attn(h, (cos, sin))
    attn.flash = True
    # <<<
print("兩條路徑的最大差異：", (out_flash - out_manual).abs().max().item())
assert torch.allclose(out_flash, out_manual, atol=1e-5)

# %% [markdown]
# ## 第 5 題：切兩段送入，驗證 KV cache 與遮罩對齊
# 把同一段 10 個 token 的輸入分成「前 6 個」與「後 4 個」：第一次 `use_cache=True` 拿到 cache，
# 第二次把後 4 個連同 cache 送進去（RoPE 的位置要從 6 開始）。後 4 個的輸出應該跟一次送 10 個時相同。
# 第二次輸入有 4 個 token 又有 cache，會走哪條路徑？遮罩加在哪幾欄？

# %%
cos10, sin10 = precompute_freqs_cis(cfg.head_dim, 64, cfg.rope_theta)
x10 = torch.randn(1, 10, 768)
with torch.no_grad():
    full, _ = attn(x10, (cos10[:10], sin10[:10]))
    # >>> TODO(5)
    #LAB out_a, cache = ...
    #LAB out_b, _ = ...
    out_a, cache = attn(x10[:, :6], (cos10[:6], sin10[:6]), use_cache=True)
    out_b, _ = attn(x10[:, 6:], (cos10[6:10], sin10[6:10]), past_key_value=cache, use_cache=True)
    # <<<
print("cache 中 K 的 shape：", tuple(cache[0].shape))
print("後 4 個的最大差異：", (full[:, 6:] - out_b).abs().max().item())
assert torch.allclose(full[:, 6:], out_b, atol=1e-5)
print("第 5 題 OK（第二次有 cache → 走手寫路徑，遮罩只加在最後 4 欄）")

# %% [markdown]
# ## 第 6 題：QK-Norm
# (a) 把輸入放大 10 倍。比較「有 QK-Norm」與「把 q_norm、k_norm 拿掉」時，attention 分數（除以 √d 之後）的標準差。
# (b) 先 Norm 再 RoPE，跟先 RoPE 再 Norm，結果一樣嗎？
#     先把 norm 權重設成全 1 試一次，再把權重設成隨機值試一次。

# %%
xb = torch.randn(1, 16, 768) * 10
c16, s16 = precompute_freqs_cis(96, 16, 1e6)
with torch.no_grad():
    q = attn.q_proj(xb).view(1, 16, 8, 96); k = attn.k_proj(xb).view(1, 16, 4, 96)
    # >>> TODO(6a)
    #LAB ...
    for name, (qq, kk) in {"有 QK-Norm": (attn.q_norm(q), attn.k_norm(k)), "沒有 QK-Norm": (q, k)}.items():
        qq, kk = apply_rotary_pos_emb(qq, kk, c16, s16)
        sc = qq.transpose(1, 2) @ repeat_kv(kk, 2).transpose(1, 2).transpose(-2, -1) / math.sqrt(96)
        print(f"{name}：分數標準差 {sc.std():.2f}")
    # <<<

norm = RMSNorm(96, eps=1e-6)
vec = torch.randn(1, 16, 1, 96)
for label in ["權重全 1", "權重隨機"]:
    if label == "權重隨機":
        with torch.no_grad(): norm.weight.copy_(torch.rand(96) * 2)
    with torch.no_grad():
        # >>> TODO(6b)
        #LAB a = ...
        #LAB b = ...
        a = apply_rotary_pos_emb(norm(vec), norm(vec), c16, s16)[0]     # 先 Norm 再 RoPE
        b = norm(apply_rotary_pos_emb(vec, vec, c16, s16)[0])           # 先 RoPE 再 Norm
        # <<<
    print(f"{label}：兩種順序的最大差異 {(a - b).abs().max().item():.2e}")

# %% [markdown]
# **結論**：權重全 1 時兩種順序幾乎相同（只差浮點誤差），因為旋轉不改變長度；權重不均勻時就不同了。

# %% [markdown]
# ## 第 7 題：logits_to_keep
# 用 `logits_to_keep=1` 只算最後一個位置，驗證它等於完整 logits 的最後一個位置。

# %%
small = MiniMindForCausalLM(MiniMindConfig(num_hidden_layers=2)).eval()
ids = torch.randint(0, 6400, (2, 20))
with torch.no_grad():
    full_logits = small(ids).logits
    # >>> TODO(7)
    #LAB last = ...
    last = small(ids, logits_to_keep=1).logits
    # <<<
print(tuple(full_logits.shape), tuple(last.shape))
assert torch.allclose(full_logits[:, -1:], last, atol=1e-5)
print("第 7 題 OK")
