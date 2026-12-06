# %% [markdown]
# # 第 13 課 Lab：知識蒸餾
#
# 搭配講義 `lecture.pdf`。CPU 即可（第 4 題約 1–2 分鐘）。直接使用 `trainer/train_distillation.py` 裡的 `distillation_loss`。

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
try:
    import datasets  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)

import re, json, random, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import PretrainDataset
from trainer.train_distillation import distillation_loss
from trainer.trainer_utils import setup_seed
tok = AutoTokenizer.from_pretrained("model")

# %% [markdown]
# ## 第 1 題：溫度讓軟標籤變平
# 老師對 4 個候選字的 logits 是 `[4.0, 2.7, 1.9, -0.6]`。算出 T = 1、1.5、4 時的 softmax 機率。
# 「汽車」（最後一個）的機率在 T=4 時是 T=1 時的幾倍？

# %%
z = torch.tensor([4.0, 2.7, 1.9, -0.6])
for T in [1, 1.5, 4]:
    # >>> TODO(1)
    #LAB p = ...
    p = torch.softmax(z / T, dim=-1)
    # <<<
    print(f"T={T:<4} 貓 {p[0]:.3f}  狗 {p[1]:.3f}  老虎 {p[2]:.3f}  汽車 {p[3]:.4f}")

# %% [markdown]
# ## 第 2 題：手算 KL，對照 F.kl_div 與 MiniMind
# (a) 依定義手算 KL(p‖q)，p = 老師機率、q = 學生機率（對每列算再取平均）。
# (b) 用 `F.kl_div` 算同一個值——注意參數順序。
# (c) 跟 MiniMind 的 `distillation_loss(student_logits, teacher_logits, temperature=1.0)` 比對。
# (d) 把順序寫反（KL(q‖p)）會得到什麼？

# %%
torch.manual_seed(0)
student_logits, teacher_logits = torch.randn(6, 10), torch.randn(6, 10)
p, q = F.softmax(teacher_logits, -1), F.softmax(student_logits, -1)
# >>> TODO(2)
#LAB manual = ...
#LAB torch_kl = ...
#LAB reversed_kl = ...
manual = (p * (p.log() - q.log())).sum(-1).mean()
torch_kl = F.kl_div(q.log(), p, reduction="batchmean")
reversed_kl = (q * (q.log() - p.log())).sum(-1).mean()
# <<<
mm = distillation_loss(student_logits, teacher_logits, temperature=1.0)
print(f"手算 {manual:.5f}｜F.kl_div {torch_kl:.5f}｜MiniMind {mm:.5f}｜順序寫反 {reversed_kl:.5f}")
assert torch.allclose(manual, torch_kl, atol=1e-5) and torch.allclose(manual, mm, atol=1e-5)

# %% [markdown]
# ## 第 3 題：T² 的作用
# 對 T = 1、2、4、8，算 `distillation_loss` 對學生 logits 的梯度 norm，分別比較「有乘 T²」（MiniMind 原樣）與「沒乘」（除回 T²）。

# %%
s = torch.randn(20, 50, requires_grad=True)
t = torch.randn(20, 50)
for T in [1, 2, 4, 8]:
    # >>> TODO(3)
    #LAB ...
    s.grad = None
    distillation_loss(s, t, T).backward()
    with_t2 = s.grad.norm().item()
    s.grad = None
    (distillation_loss(s, t, T) / T ** 2).backward()
    without_t2 = s.grad.norm().item()
    # <<<
    print(f"T={T}：有乘 T² 的梯度 {with_t2:.4f}；沒乘 {without_t2:.5f}")

# %% [markdown]
# ## 第 4 題：迷你蒸餾實驗
# - 老師：`hidden 128、2 層`，用 README 語料的前一半訓練。
# - 學生：`hidden 64、1 層`，只用其中**四分之一**的資料訓練，在另外**沒看過的四分之一**上測試。
# - 比較 α = 1（只用硬標籤）、0.5（混合）、0（只用蒸餾）三種學生，T = 1.5。
#
# loss 的寫法照 `train_distillation.py` 第 59–93 行：logits 錯開一格、只在 label 不是 -100 的位置算。

# %%
t_ = open("README.md", encoding="utf-8").read()
t_ = re.sub(r"```.*?```", "", t_, flags=re.S)
lines = [l.strip() for l in t_.splitlines() if len(l.strip()) > 20 and not l.lstrip().startswith(("|", "<", "!", "[", "#")) and "README_en" not in l]
os.makedirs("_lab_tmp", exist_ok=True)
with open("_lab_tmp/pretrain_tiny.jsonl", "w", encoding="utf-8") as f:
    f.write("\n".join(json.dumps({"text": l}, ensure_ascii=False) for l in lines))
ds = PretrainDataset("_lab_tmp/pretrain_tiny.jsonl", tok, max_length=64)
n = len(ds); idx = list(range(n)); random.Random(0).shuffle(idx)
teacher_idx, student_idx, test_idx = idx[: n // 2], idx[: n // 4], idx[n // 2:]

def eval_ce(m, ids):
    m.eval(); total = 0.0; cnt = 0
    with torch.no_grad():
        for x, y in DataLoader(Subset(ds, ids), batch_size=32):
            total += m(x, labels=y).loss.item(); cnt += 1
    m.train(); return total / cnt

setup_seed(0)
teacher = MiniMindForCausalLM(MiniMindConfig(hidden_size=128, num_hidden_layers=2))
opt = torch.optim.AdamW(teacher.parameters(), lr=3e-3)
for _ in range(15):
    for x, y in DataLoader(Subset(ds, teacher_idx), batch_size=16, shuffle=True):
        teacher(x, labels=y).loss.backward(); opt.step(); opt.zero_grad()
teacher.eval()
print(f"老師在測試集的 CE：{eval_ce(teacher, test_idx):.3f}")

for alpha in [1.0, 0.5, 0.0]:
    setup_seed(1)
    student = MiniMindForCausalLM(MiniMindConfig(hidden_size=64, num_hidden_layers=1))
    opt = torch.optim.AdamW(student.parameters(), lr=3e-3)
    for _ in range(25):
        for x, y in DataLoader(Subset(ds, student_idx), batch_size=16, shuffle=True):
            # >>> TODO(4)
            #LAB ...
            s_logits = student(x).logits[..., :-1, :]
            with torch.no_grad():
                t_logits = teacher(x).logits[..., :-1, :]
            labels = y[..., 1:]
            mask = (labels != -100).reshape(-1)
            ce = F.cross_entropy(s_logits.reshape(-1, 6400), labels.reshape(-1), ignore_index=-100)
            kd = distillation_loss(s_logits.reshape(-1, 6400)[mask], t_logits.reshape(-1, 6400)[mask], temperature=1.5)
            loss = alpha * ce + (1 - alpha) * kd
            # <<<
            loss.backward(); opt.step(); opt.zero_grad()
    print(f"α={alpha}：訓練集 CE {eval_ce(student, student_idx):.3f}，測試集 CE {eval_ce(student, test_idx):.3f}")

# %% [markdown]
# **想一想**：只用硬標籤的學生，訓練集 loss 最低、測試集卻最差，為什麼？把 `setup_seed(1)` 換成其他種子再跑幾次，結論穩定嗎？
