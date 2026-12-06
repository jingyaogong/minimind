"""產生第 2 課講義用的圖（輸出到 fig/）。"""
import math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f and f.endswith(".ttc"):
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
os.makedirs("fig", exist_ok=True)
BLUE, ORANGE, RED, GREEN = "#1F5FA8", "#D9822B", "#C62828", "#2E7D32"

# 1. 學習率：太小 / 剛好 / 太大，在 L(w) = (w-3)^2 上走 8 步
fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
ws = [i / 50 for i in range(-100, 451)]
for ax, (lr, title, c) in zip(axes, [(0.05, "η = 0.05：太小，走很慢", ORANGE),
                                     (0.3, "η = 0.3：剛好", GREEN),
                                     (1.05, "η = 1.05：太大，發散", RED)]):
    ax.plot(ws, [(w - 3) ** 2 for w in ws], color="#999", lw=1.2)
    w, path = -1.0, [-1.0]
    for _ in range(8):
        w = w - lr * 2 * (w - 3)
        path.append(w)
    ax.plot(path, [(p - 3) ** 2 for p in path], "o-", color=c, ms=4, lw=1.2)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("參數 w")
    ax.set_ylim(-1, 26)
    ax.set_xlim(-2, 9)
axes[0].set_ylabel("loss L(w)")
fig.tight_layout()
fig.savefig("fig/lr.pdf")

# 2. MiniMind 的學習率排程 get_lr（trainer/trainer_utils.py 第 57–62 行）
def get_lr(step, total, lr, warmup_ratio=0.0):
    warmup = max(1, int(warmup_ratio * total)) if warmup_ratio > 0 else 0
    if step < warmup:
        return lr * (step + 1) / warmup
    angle = math.pi * (step - warmup) / max(1, total - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))

fig, ax = plt.subplots(figsize=(6.2, 2.5))
total = 1000
ax.plot(range(total), [get_lr(s, total, 5e-4) for s in range(total)], color=BLUE, label="warmup_ratio=0（預設）")
ax.plot(range(total), [get_lr(s, total, 5e-4, 0.1) for s in range(total)], color=ORANGE, ls="--", label="warmup_ratio=0.1")
ax.set_xlabel("訓練步數（step）")
ax.set_ylabel("學習率")
ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig/lr_schedule.pdf")
print("figures done")
