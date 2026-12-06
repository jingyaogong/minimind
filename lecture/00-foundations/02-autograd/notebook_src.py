# %% [markdown]
# # 第 2 課 Lab：自動微分與梯度下降
#
# 搭配講義 `lecture.pdf`。這一課只需要 CPU。

# %%
import warnings; warnings.filterwarnings("ignore")
import torch
import matplotlib.pyplot as plt
_ = torch.manual_seed(0)

# %% [markdown]
# ## 第 1 題：數值微分
# $L(w) = (2w - 10)^2$。用講義第 2 節的近似公式 $\frac{L(w+h)-L(w)}{h}$，取 $h=10^{-4}$，
# 算出 $w=3$ 時的導數。再用紙筆推出精確值，填在 `exact`。

# %%
def L(w):
    return (2 * w - 10) ** 2

# >>> TODO(1)
#LAB numeric = ...
#LAB exact = ...
h = 1e-4
numeric = (L(3 + h) - L(3)) / h
exact = 2 * (2 * 3 - 10) * 2        # 鏈鎖律：2(2w-10) * 2 = -16
# <<<
print("數值微分：", numeric, " 精確值：", exact)
assert abs(numeric - exact) < 1e-2
print("第 1 題 OK")

# %% [markdown]
# ## 第 2 題：讓 autograd 幫你算
# 用 `requires_grad=True` 和 `backward()` 算同一個導數，確認跟第 1 題一樣。

# %%
# >>> TODO(2)
#LAB w = ...
#LAB loss = ...
#LAB ...
w = torch.tensor(3.0, requires_grad=True)
loss = (2 * w - 10) ** 2
loss.backward()
# <<<
print("autograd：", w.grad)
assert w.grad.item() == -16
print("第 2 題 OK")

# %% [markdown]
# ## 第 3 題：驗證講義上的計算圖
# 講義第 4 節的例子：$L=(wx+b-y)^2$，$w=3,b=1,x=2,y=10$。講義手算得到 $\partial L/\partial w=-12$、$\partial L/\partial b=-6$。
# 用 autograd 驗證。再想一想：如果 `x` 也設 `requires_grad=True`，`x.grad` 會是多少？先猜再驗。

# %%
# >>> TODO(3)
#LAB ...
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(10.0)
L3 = (w * x + b - y) ** 2
L3.backward()
print(w.grad, b.grad, x.grad)      # x.grad = -6 * w = -18
assert (w.grad.item(), b.grad.item()) == (-12, -6)
# <<<

# %% [markdown]
# ## 第 4 題：完全不用 autograd，手寫梯度下降擬合直線
# 資料是 $y = 2x + 1$ 加上一點雜訊。模型 $\hat y = wx + b$，loss 用 MSE：$L=\frac1N\sum(\hat y_i - y_i)^2$。
#
# 請自己推出 $\partial L/\partial w$ 和 $\partial L/\partial b$ 的公式，寫進迴圈。
# 提示：$\partial L/\partial w = \frac{2}{N}\sum(\hat y_i-y_i)x_i$。

# %%
xs = torch.linspace(-3, 3, 50)
ys = 2 * xs + 1 + 0.3 * torch.randn(50)
w, b, lr = 0.0, 0.0, 0.05
history = []
for step in range(200):
    pred = w * xs + b
    loss = ((pred - ys) ** 2).mean()
    history.append(loss.item())
    # >>> TODO(4): 算梯度、更新 w 和 b
    #LAB dw = ...
    #LAB db = ...
    #LAB w = ...
    #LAB b = ...
    dw = (2 * (pred - ys) * xs).mean()
    db = (2 * (pred - ys)).mean()
    w = w - lr * dw
    b = b - lr * db
    # <<<
print(f"w = {float(w):.3f}, b = {float(b):.3f}（正確答案約 2, 1）")
assert abs(w - 2) < 0.1 and abs(b - 1) < 0.15
plt.figure(figsize=(5, 2.5)); plt.plot(history); plt.xlabel("step"); plt.ylabel("loss"); plt.yscale("log"); plt.show()
print("第 4 題 OK")

# %% [markdown]
# ## 第 5 題：改用 autograd，並觀察「忘記歸零」的後果
# (a) 把第 4 題改寫成 autograd 版本（梯度由 `loss.backward()` 算）。
# (b) 把 `.grad.zero_()` 那兩行註解掉再跑一次，看最後的 w、b 和 loss 曲線變成什麼樣子。

# %%
def fit(zero_grad=True, lr=0.05, steps=200):
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    hist = []
    for step in range(steps):
        loss = ((w * xs + b - ys) ** 2).mean()
        hist.append(loss.item())
        # >>> TODO(5a): backward、在 no_grad 裡更新、(視 zero_grad 參數) 歸零
        #LAB ...
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        if zero_grad:
            w.grad.zero_()
            b.grad.zero_()
        # <<<
    return w.item(), b.item(), hist

w_ok, b_ok, h_ok = fit(zero_grad=True)
w_bad, b_bad, h_bad = fit(zero_grad=False)
print(f"有歸零：w={w_ok:.3f}, b={b_ok:.3f}")
print(f"沒歸零：w={w_bad:.3f}, b={b_bad:.3f}")
plt.figure(figsize=(5, 2.5)); plt.plot(h_ok, label="with zero_grad"); plt.plot(h_bad, label="without zero_grad")
plt.yscale("log"); plt.legend(); plt.show()
assert abs(w_ok - 2) < 0.1

# %% [markdown]
# **想一想**：沒歸零時，第 k 步實際用的「梯度」是什麼？為什麼 loss 會震盪？（答：是前 k 步所有梯度的總和，
# 像一顆有慣性、而且越滾越快的球，會衝過谷底。）

# %% [markdown]
# ## 第 6 題：學習率實驗
# 用 `fit()` 試 `lr = 0.005, 0.05, 0.2, 0.6`，各跑 100 步，把四條 loss 曲線畫在同一張圖。
# 哪一個發散了？

# %%
plt.figure(figsize=(5, 2.8))
# >>> TODO(6)
#LAB ...
for lr in [0.005, 0.05, 0.2, 0.6]:
    *_, h = fit(lr=lr, steps=100)
    plt.plot(h, label=f"lr={lr}")
# <<<
plt.yscale("log"); plt.ylim(1e-2, 1e6); plt.legend(); plt.xlabel("step"); plt.show()

# %% [markdown]
# ## 第 7 題：梯度累積 = 大 batch（MiniMind `train_pretrain.py` 第 36–47 行）
#
# 用一個小網路驗證：
# - **做法 A**：一次把 32 筆資料丟進去，算 loss（平均）、backward。
# - **做法 B**：把 32 筆切成 4 份、每份 8 筆，每份的 loss **除以 4** 再 backward，**中間不歸零**。
#
# 兩種做法得到的 `.grad` 應該一模一樣。

# %%
net = torch.nn.Linear(10, 1)        # 第 3 課會正式介紹，這裡只當成「有參數的函式」
X = torch.randn(32, 10)
Y = torch.randn(32, 1)

# 做法 A
net.zero_grad()
loss = ((net(X) - Y) ** 2).mean()
loss.backward()
grad_A = net.weight.grad.clone()

# 做法 B
net.zero_grad()
accumulation_steps = 4
# >>> TODO(7)
#LAB for i in range(accumulation_steps):
#LAB     ...
for i in range(accumulation_steps):
    xb, yb = X[i * 8:(i + 1) * 8], Y[i * 8:(i + 1) * 8]
    loss = ((net(xb) - yb) ** 2).mean() / accumulation_steps
    loss.backward()
# <<<
grad_B = net.weight.grad.clone()

print("最大差異：", (grad_A - grad_B).abs().max().item())
assert torch.allclose(grad_A, grad_B, atol=1e-6)
print("第 7 題 OK：梯度累積和大 batch 的梯度完全相同")

# %% [markdown]
# ## 加碼：梯度裁剪
# 製造一個梯度很大的情況，呼叫 `clip_grad_norm_`，比較裁剪前後梯度的 norm 與方向。

# %%
net.zero_grad()
loss = ((net(X) * 1000 - Y) ** 2).mean()
loss.backward()
g_before = torch.cat([p.grad.flatten() for p in net.parameters()]).clone()
total_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
g_after = torch.cat([p.grad.flatten() for p in net.parameters()])
print("裁剪前 norm：", g_before.norm().item())
print("裁剪後 norm：", g_after.norm().item())
print("方向相同嗎（cosine）：", torch.nn.functional.cosine_similarity(g_before, g_after, dim=0).item())
