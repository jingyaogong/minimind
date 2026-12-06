# %% [markdown]
# # 第 15 課 Lab：強化學習——PPO、GRPO 與 CISPO
#
# 搭配講義 `lecture.pdf`。CPU 即可（第 5 題約 40 秒）。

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
import matplotlib.pyplot as plt
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import setup_seed, rep_penalty

# %% [markdown]
# ## 第 1 題：baseline 的作用
# 5 台吃角子老虎機，平均獎勵 `[3.0, 3.5, 4.0, 4.5, 5.0]`（每次再加標準差 0.5 的雜訊），策略是 5 個 logits 的 softmax。
# 每次抽 16 次，用策略梯度估計 ∇J：(a) 權重 = r (b) 權重 = r − 這 16 次的平均（baseline）。
#
# (a) 在同一個策略下重複估計 5000 次，比較兩種估計的**平均值**（方向）與**變異數**。
# (b) 把所有獎勵加上 20（每台機器都多 20 分，誰比較好並沒有改變），各用 SGD 訓練 300 步、5 個種子，
#     比較最後選到最好那台的機率。

# %%
means = torch.tensor([3.0, 3.5, 4.0, 4.5, 5.0])

def grad_estimate(logits, use_baseline, offset=0.0):
    probs = torch.softmax(logits, -1)
    a = torch.multinomial(probs, 16, replacement=True)
    r = means[a] + offset + 0.5 * torch.randn(16)
    # >>> TODO(1)
    #LAB weight = ...
    #LAB loss = ...
    weight = r - r.mean() if use_baseline else r
    loss = -(weight * torch.log(probs[a])).mean()
    # <<<
    return loss

torch.manual_seed(0)
logits = torch.zeros(5, requires_grad=True)
for ub in [False, True]:
    gs = torch.stack([torch.autograd.grad(grad_estimate(logits, ub), logits)[0] for _ in range(5000)])
    print(f"{'有' if ub else '沒有'} baseline：平均 {[round(v, 3) for v in gs.mean(0).tolist()]}，總變異數 {gs.var(0).sum():.3f}")

def train(use_baseline, seed, steps=300, lr=0.02):
    torch.manual_seed(seed)
    lg = torch.zeros(5, requires_grad=True)
    opt = torch.optim.SGD([lg], lr=lr)
    for _ in range(steps):
        loss = grad_estimate(lg, use_baseline, offset=20.0)
        opt.zero_grad(); loss.backward(); opt.step()
    return torch.softmax(lg, -1)[4].item()

print("獎勵 +20 後，300 步選到最好那台的機率（5 個種子）：")
print("  沒有 baseline：", [round(train(False, s), 2) for s in range(5)])
print("  有 baseline  ：", [round(train(True, s), 2) for s in range(5)])

# %% [markdown]
# **觀察**：兩種估計的平均方向幾乎一樣，但有 baseline 時變異數小了一個數量級以上。獎勵整體加 20 之後，沒有 baseline 的訓練結果在不同種子間差很多（有時甚至往錯的方向走），有 baseline 則很穩定。
# 細心的話會發現兩者的平均值有一點點差異：這裡的 baseline 是「包含自己在內的 16 次平均」。可以證明 r_i − 平均 = (15/16)·(r_i − 不含自己的平均)，而「不含自己的平均」是合法的 baseline，所以只是整體縮小 15/16 倍、方向不變（GRPO 的組內平均也是如此，見講義 6.1 節）。

# %% [markdown]
# ## 第 2 題：組內優勢與退化組
# 照 `train_grpo.py` 第 115–118 行，對 `rewards`（2 個問題 × 每題 6 個回答）算出優勢。
# 再把第 2 題的 6 個回答改成同樣分數，看看會發生什麼事。

# %%
def group_adv(rewards, G):
    # >>> TODO(2)
    #LAB ...
    g = rewards.view(-1, G)
    mean_r = g.mean(1).repeat_interleave(G)
    std_r = g.std(1, unbiased=False).repeat_interleave(G)
    return (rewards - mean_r) / (std_r + 1e-4)
    # <<<

r = torch.tensor([1.0, 2.0, 0.5, 3.0, 2.5, 1.0,    -1.0, 0.0, 2.0, -0.5, 1.5, 0.5])
print(group_adv(r, 6).view(2, 6))
r_degenerate = torch.tensor([1.0, 2.0, 0.5, 3.0, 2.5, 1.0,    0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
print(group_adv(r_degenerate, 6).view(2, 6))

# %% [markdown]
# ## 第 3 題：k3 KL 估計
# 兩個 10 類的分布 π（模型）與 π_ref。依講義：從 π 抽樣，計算 `exp(u) − u − 1`（u = log π_ref − log π）。
# (a) 每個樣本的值都 ≥ 0 嗎？(b) 平均值跟精確的 KL(π‖π_ref) 一樣嗎？抽 10 萬次比較。

# %%
torch.manual_seed(0)
pi = torch.softmax(torch.randn(10), -1)
pi_ref = torch.softmax(torch.randn(10), -1)
exact = (pi * (pi.log() - pi_ref.log())).sum()
samples = torch.multinomial(pi, 100_000, replacement=True)
# >>> TODO(3)
#LAB u = ...
#LAB k3 = ...
u = pi_ref.log()[samples] - pi.log()[samples]
k3 = torch.exp(u) - u - 1
# <<<
print(f"最小值 {k3.min():.4f}（≥0？{bool((k3 >= 0).all())}）；k3 平均 {k3.mean():.4f}；精確 KL {exact:.4f}")

# %% [markdown]
# ## 第 4 題：GRPO 裁剪 vs. CISPO 的梯度
# 對單一 token：logπ 是要求梯度的變數，logπ_old 固定。分別取 ratio = 1.0、1.5、0.5，A = +1、−1，
# 計算兩種 per-token loss（照 `train_grpo.py` 第 128–136 行，ε = 0.2、ε_high = 5，先忽略 KL）對 logπ 的梯度。
# 哪些情況 GRPO 的梯度是 0？CISPO 呢？

# %%
def grads(ratio_value, A):
    out = {}
    for kind in ["grpo", "cispo"]:
        logp = torch.tensor(math.log(ratio_value), requires_grad=True)   # 讓 logπ − logπ_old = log(ratio)
        old = torch.tensor(0.0)
        ratio = torch.exp(logp - old)
        # >>> TODO(4)
        #LAB loss = ...
        if kind == "cispo":
            loss = -(torch.clamp(ratio, max=5.0).detach() * A * logp)
        else:
            loss = -torch.min(ratio * A, torch.clamp(ratio, 0.8, 1.2) * A)
        # <<<
        loss.backward()
        out[kind] = round(logp.grad.item(), 3)
    return out

for rv in [1.0, 1.5, 0.5]:
    for A in [1.0, -1.0]:
        print(f"ratio={rv}, A={A:+}：", grads(rv, A))

# %% [markdown]
# **觀察**：ratio = 1 時兩者梯度相同（都是 −A）。ratio 超出 [0.8, 1.2] 且方向「已經改善」時（例如 ratio=1.5、A=+1），GRPO 的梯度變成 0，CISPO 仍然有梯度。

# %% [markdown]
# ## 第 5 題：迷你 GRPO（密集獎勵 vs. 稀疏獎勵）
# 一個隨機初始化的小 MiniMind，從 bos 開始生成 12 個 token。獎勵是規則式的：
# - **密集**：生成的 token 落在一個「目標集合」（640 個 token，約佔詞表 10%）的比例。
# - **稀疏**：12 個 token **全部**落在目標集合裡才得 1 分，否則 0（隨機生成時機率約 0.1^12）。
#
# 每步 4 個提示 × 每題 8 個回答，照 `train_grpo.py` 的流程：生成（記錄舊 log 機率）→ 獎勵 → 組內優勢 → k3 KL → 裁剪 loss。
# 注意：MiniMind 的 `generate` 在 `inference_mode` 下執行，輸出要先 `.clone()` 才能拿去算梯度（`rollout_engine.py` 第 84 行也是這樣做）。
# 同時印出 |ratio − 1| 的最大值，驗證講義說的「比值恆為 1」。

# %%
G, B, R = 8, 4, 12

def logps_of(model, seq):
    lp = F.log_softmax(model(seq).logits[:, :-1], -1).gather(2, seq[:, 1:, None]).squeeze(-1)
    return lp[:, -R:]

def train_grpo(reward_fn, steps=150, beta=0.02, eps=0.2, lr=3e-3):
    setup_seed(0)
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=64, num_hidden_layers=1))
    ref = MiniMindForCausalLM(MiniMindConfig(hidden_size=64, num_hidden_layers=1))
    ref.load_state_dict(model.state_dict()); ref.eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    prompt = torch.ones(B, 1, dtype=torch.long)
    for step in range(steps):
        model.eval()
        with torch.no_grad():
            out = model.generate(prompt.repeat_interleave(G, 0), max_new_tokens=R, do_sample=True,
                                 temperature=1.0, top_k=0, top_p=1.0, eos_token_id=None).clone()
            old = logps_of(model, out)
        model.train()
        rewards = reward_fn(out[:, -R:])
        # >>> TODO(5)
        #LAB ...
        adv = group_adv(rewards, G)
        pol = logps_of(model, out)
        with torch.no_grad():
            ref_lp = logps_of(ref, out)
        kl = torch.exp(ref_lp - pol) - (ref_lp - pol) - 1
        ratio = torch.exp(pol - old)
        loss = -(torch.min(ratio * adv[:, None], torch.clamp(ratio, 1 - eps, 1 + eps) * adv[:, None]) - beta * kl).mean()
        # <<<
        loss.backward(); opt.step(); opt.zero_grad()
        if step % 30 == 0 or step == steps - 1:
            print(f"  step {step:3d}  平均獎勵 {rewards.mean():.3f}  獎勵變異數 {rewards.var():.4f}  max|ratio-1| {(ratio - 1).abs().max():.1e}")

target = torch.zeros(6400, dtype=torch.bool); target[1000:1640] = True
print("密集獎勵：")
train_grpo(lambda c: target[c].float().mean(-1))
print("稀疏獎勵（12 個 token 全部命中才給分）：")
train_grpo(lambda c: target[c].all(-1).float())

# %% [markdown]
# **想一想**：稀疏獎勵時，獎勵的變異數是多少？優勢是多少？這跟 README 說的「獎勵稀疏」與「退化組」是同一件事嗎？

# %% [markdown]
# ## 第 6 題：MiniMind 的規則獎勵
# 依 `train_grpo.py` 第 48–54 行，寫出規則獎勵（不含獎勵模型），對下面幾個回答計算。
# `rep_penalty` 直接從 `trainer_utils` 匯入。

# %%
def rule_reward(response):
    # >>> TODO(6)
    #LAB ...
    r = 0.5 if 20 <= len(response.strip()) <= 800 else -0.5
    answer = response
    if "</think>" in response:
        thinking, answer = response.split("</think>", 1)
        r += 1.0 if 20 <= len(thinking.strip()) <= 300 else -0.5
        r += 0.25 if response.count("</think>") == 1 else -0.25
        answer = answer.strip()
    r -= rep_penalty(answer)
    return r
    # <<<

examples = {
    "太短": "好的。",
    "正常回答": "天空看起來是藍色的，是因為短波長的藍光更容易被空氣分子散射，所以從各個方向進入眼睛的藍光比較多。",
    "有思考": "使用者問天空為什麼是藍色，我應該從光的散射來解釋，並且簡單易懂。</think>因為藍光波長短，容易被大氣散射。",
    "一直重複": "天空是藍色的天空是藍色的天空是藍色的天空是藍色的天空是藍色的天空是藍色的天空是藍色的",
}
for name, text in examples.items():
    print(f"{name:<6}：規則獎勵 {rule_reward(text):+.3f}（重複懲罰 {rep_penalty(text.split('</think>')[-1]):.3f}）")
