# %% [markdown]
# # 第 9 課 Lab：MoE 混合專家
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

import torch
import torch.nn.functional as F
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, MOEFeedForward
from trainer.trainer_utils import get_model_params
_ = torch.manual_seed(0)
cfg = MiniMindConfig(use_moe=True)

# %% [markdown]
# ## 第 1 題：總參數與啟用參數
# 只用設定值算出：(a) 一個專家的參數量 (b) MoE 版總參數 (c) 啟用參數（每個 token 實際經過的）。
# 提示：dense 版是 63,912,192；MoE 版每層多了 3 個專家和一個路由器。

# %%
H, I, L, E = 768, 2432, 8, 4
dense_total = 63_912_192
# >>> TODO(1)
#LAB one_expert = ...
#LAB moe_total = ...
#LAB active = ...
one_expert = 3 * H * I
router = H * E
moe_total = dense_total + L * ((E - 1) * one_expert + router)
active = dense_total + L * router
# <<<
model = MiniMindForCausalLM(cfg)
real_total = sum(p.numel() for p in model.parameters())
print(f"一個專家 {one_expert:,}；你算的總參數 {moe_total:,}，實際 {real_total:,}；啟用參數 {active:,}")
get_model_params(model, cfg)
assert moe_total == real_total

# %% [markdown]
# ## 第 2 題：手寫 top-1 MoE
# 從一個 `MOEFeedForward` 取出 `gate` 與 `experts`，**不呼叫 `moe(x)`**：對每個 token 算路由機率、取最高的專家，
# 把 token 交給那個專家（權重 1）。結果要跟模組輸出相同。

# %%
moe = MOEFeedForward(cfg).train()
x = torch.randn(2, 6, 768)
with torch.no_grad():
    ref = moe(x)
    # >>> TODO(2)
    #LAB ...
    xf = x.view(-1, 768)
    choice = F.softmax(moe.gate(xf), dim=-1).argmax(dim=-1)
    mine = torch.stack([moe.experts[e](xf[t]) for t, e in enumerate(choice.tolist())]).view(2, 6, 768)
    # <<<
print("最大差異：", (mine - ref).abs().max().item())
assert torch.allclose(mine, ref, atol=1e-5)
print("第 2 題 OK")

# %% [markdown]
# ## 第 3 題：直通技巧
# (a) 用講義的公式 `w = p - p.detach() + 1` 驗證：數值是 1，對 p 的梯度是 1。
# (b) 把 `router_aux_loss_coef` 設成 0（只看主 loss），對 MoE 輸出做 backward，路由器 `gate.weight` 有沒有梯度？
# (c) 如果把 MiniMind 的寫法換成「權重 = p / p」（數學上也等於 1），路由器還有梯度嗎？

# %%
p = torch.tensor(0.37, requires_grad=True)
# >>> TODO(3a)
#LAB w = ...
w = p - p.detach() + 1.0
# <<<
w.backward()
print("w 的數值：", w.item(), " dw/dp：", p.grad.item())

cfg0 = MiniMindConfig(use_moe=True, router_aux_loss_coef=0.0)
moe0 = MOEFeedForward(cfg0).train()
xx = torch.randn(2, 6, 768)
# >>> TODO(3b)
#LAB ...
moe0(xx).pow(2).mean().backward()
print("(b) 路由器梯度的 norm：", moe0.gate.weight.grad.norm().item())
# <<<

moe0.zero_grad()
with torch.no_grad():
    choice = F.softmax(moe0.gate(xx.view(-1, 768)), -1).argmax(-1)
scores = F.softmax(moe0.gate(xx.view(-1, 768)), -1)
pp = scores.gather(1, choice[:, None])
w_naive = pp / pp                                                      # 數值也是 1
out = torch.stack([moe0.experts[e](xx.view(-1, 768)[t]) for t, e in enumerate(choice.tolist())]) * w_naive
out.pow(2).mean().backward()
g = moe0.gate.weight.grad
print("(c) p/p 寫法的路由器梯度 norm：", 0.0 if g is None else g.norm().item())

# %% [markdown]
# **結論**：p/p 雖然也等於 1，但它對 p 的梯度是 0（上面印出的極小值只是浮點誤差），路由器學不到東西；直通寫法則保留了梯度。

# %% [markdown]
# ## 第 4 題：手算輔助 loss
# (a) 依講義公式 `α·E·Σ f_i·P_i`，從 `scores` 與 `topk_idx` 算出 aux loss，跟模組的 `moe.aux_loss` 比對。
# (b) 用人造的 scores 算兩個極端：完全平均（每個 token 對 4 個專家的機率都是 0.25，且 token 平均分到 4 個專家），
#     以及全部崩塌到專家 0（機率 1）。應該分別是 α 與 4α。

# %%
def aux_loss(scores, topk_idx, E=4, alpha=5e-4):
    # >>> TODO(4a)
    #LAB ...
    f = F.one_hot(topk_idx, E).float().mean(0)          # (k, E)
    P = scores.mean(0)                                  # (E,)
    return (f * P).sum() * E * alpha
    # <<<

xf = x.view(-1, 768)
sc = F.softmax(moe.gate(xf), -1)
_, idx = torch.topk(sc, 1, -1)
moe(x)
print("你算的：", aux_loss(sc, idx).item(), " 模組的：", moe.aux_loss.item())
assert torch.allclose(aux_loss(sc, idx), moe.aux_loss)

N = 400
uniform_scores = torch.full((N, 4), 0.25)
uniform_idx = torch.arange(N).remainder(4)[:, None]
collapsed_scores = torch.tensor([[1.0, 0, 0, 0]]).repeat(N, 1)
collapsed_idx = torch.zeros(N, 1, dtype=torch.long)
# >>> TODO(4b)
#LAB a_uni = ...
#LAB a_col = ...
a_uni = aux_loss(uniform_scores, uniform_idx)
a_col = aux_loss(collapsed_scores, collapsed_idx)
# <<<
print(f"完全平均：{a_uni.item():.2e}  全部崩塌：{a_col.item():.2e}")
assert torch.isclose(a_uni, torch.tensor(5e-4)) and torch.isclose(a_col, torch.tensor(2e-3))

# %% [markdown]
# ## 第 5 題：各專家分到幾個 token
# 隨機初始化的路由器，對 1000 個隨機 token，各專家分到多少？大致平均嗎？
# 再把路由器第 0 列的權重放大（模擬「專家 0 一開始稍微受歡迎」），看分佈怎麼變、aux loss 怎麼變。

# %%
xs = torch.randn(1000, 768)
with torch.no_grad():
    for label in ["隨機初始化", "專家 0 被偏好"]:
        if label == "專家 0 被偏好":
            moe.gate.weight[0] += 0.05 * xs.mean(0) / xs.mean(0).norm() * 20
        # >>> TODO(5)
        #LAB counts = ...
        s = F.softmax(moe.gate(xs), -1)
        counts = torch.bincount(s.argmax(-1), minlength=4)
        # <<<
        print(f"{label}：各專家 token 數 {counts.tolist()}，aux loss {aux_loss(s, s.argmax(-1, keepdim=True)).item():.2e}")
