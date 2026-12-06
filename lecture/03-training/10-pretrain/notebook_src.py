# %% [markdown]
# # 第 10 課 Lab：預訓練全流程
#
# 搭配講義 `lecture.pdf`。CPU 即可（第 3 題約 1 分鐘）。
# 我們用 MiniMind 的 `README.md` 句子當迷你語料，並直接使用 repo 裡真正的 `PretrainDataset`、`get_lr`、`SkipBatchSampler`。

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

import re, json, math, time, copy, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import get_lr, SkipBatchSampler, setup_seed
tok = AutoTokenizer.from_pretrained("model")

# 把 README 的句子寫成預訓練格式的 jsonl
t = open("README.md", encoding="utf-8").read()
t = re.sub(r"```.*?```", "", t, flags=re.S)
lines = [l.strip() for l in t.splitlines() if len(l.strip()) > 20 and not l.lstrip().startswith(("|", "<", "!", "[", "#")) and "README_en" not in l]
os.makedirs("_lab_tmp", exist_ok=True)
with open("_lab_tmp/pretrain_tiny.jsonl", "w", encoding="utf-8") as f:
    for l in lines:
        f.write(json.dumps({"text": l}, ensure_ascii=False) + "\n")
print("語料行數：", len(lines))

# %% [markdown]
# ## 第 1 題：檢查一筆資料
# 用 `PretrainDataset(..., max_length=64)` 讀入，取第 0 筆，回答：
# (a) 第一個 token 是什麼？eos 在哪個位置？(b) labels 裡有幾個 -100？它們對應到什麼？
# (c) 整個資料集裡，padding 佔了全部 token 位置的幾 %？（這就是講義說的「padding 浪費」）

# %%
ds = PretrainDataset("_lab_tmp/pretrain_tiny.jsonl", tok, max_length=64)
x, y = ds[0]
print(tok.decode(x[:30]), "...")
# >>> TODO(1)
#LAB first_token = ...
#LAB eos_pos = ...
#LAB n_ignore = ...
#LAB pad_ratio = ...
first_token = tok.convert_ids_to_tokens(int(x[0]))
eos_pos = (x == tok.eos_token_id).nonzero().flatten().tolist()
n_ignore = int((y == -100).sum())
pad_ratio = sum(int((ds[i][1] == -100).sum()) for i in range(len(ds))) / (len(ds) * 64)
# <<<
print("第一個 token：", first_token, "；eos 位置：", eos_pos, "；-100 的個數：", n_ignore)
print(f"整個資料集 padding 比例：{pad_ratio:.1%}")
assert first_token == "<|im_start|>" and n_ignore == int((x == tok.pad_token_id).sum())

# %% [markdown]
# ## 第 2 題：三種浮點格式的範圍
# 把 1e-8、1e-5、70000 分別轉成 float16 和 bfloat16，看哪些變成 0 或 inf。
# 這解釋了為什麼 float16 訓練需要 `GradScaler`、bfloat16 不需要。

# %%
for v in [1e-8, 1e-5, 70000.0]:
    # >>> TODO(2)
    #LAB h = ...
    #LAB b = ...
    h = torch.tensor(v).to(torch.float16).item()
    b = torch.tensor(v).to(torch.bfloat16).item()
    # <<<
    print(f"{v:>10}: float16 → {h:<12.4g} bfloat16 → {b:.4g}")
print("float16 最大值", torch.finfo(torch.float16).max, "；bfloat16 最大值", torch.finfo(torch.bfloat16).max)

# %% [markdown]
# ## 第 3 題：迷你預訓練
# 用講義的訓練骨架（`get_lr` 餘弦排程、梯度累積 2 步、梯度裁剪 1.0、AdamW），
# 訓練一個 `hidden_size=128, num_hidden_layers=2` 的小 MiniMind 20 個 epoch。
# 資料順序照 `train_pretrain.py` 第 153–155 行：每個 epoch 用 `setup_seed(seed + epoch)` 再 `randperm`，交給 `SkipBatchSampler`。
#
# 訓練完，用預訓練權重的方式（`bos_token + 開頭`，`eval_llm.py` 第 77 行）讓它接話。

# %%
def train(model, opt, epochs, batch_size=16, accum=2, lr=3e-3, seed=42, start_step=0, stop_at=None, log=True):
    """回傳每個 micro-step 的 loss；stop_at 讓訓練在某一步『中斷』"""
    losses, step = [], 0
    iters = math.ceil(len(ds) / batch_size)
    for epoch in range(epochs):
        setup_seed(seed + epoch)
        indices = torch.randperm(len(ds)).tolist()
        # >>> TODO(3)
        #LAB ...
        skip = max(0, start_step - epoch * iters) if start_step > epoch * iters else 0
        if skip >= iters:
            step += iters
            continue
        loader = DataLoader(ds, batch_sampler=SkipBatchSampler(indices, batch_size, skip))
        step += skip
        for input_ids, labels in loader:
            step += 1
            for g in opt.param_groups:
                g["lr"] = get_lr(step, epochs * iters, lr)
            loss = model(input_ids, labels=labels).loss / accum
            loss.backward()
            if step % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            losses.append(loss.item() * accum)
            if log and step % 100 == 1:
                print(f"step {step:4d}  loss {losses[-1]:.3f}")
            if stop_at is not None and step == stop_at:
                return losses
        # <<<
    return losses

setup_seed(42)
model = MiniMindForCausalLM(MiniMindConfig(hidden_size=128, num_hidden_layers=2))
print(f"參數量 {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
t0 = time.time()
losses = train(model, opt, epochs=20)
print(f"最後 loss {losses[-1]:.3f}，耗時 {time.time()-t0:.0f} 秒；起點 {losses[0]:.3f} vs ln(6400) = {math.log(6400):.3f}")

model.eval()
for prompt in ["MiniMind", "预训练"]:
    ids = tok(tok.bos_token + prompt, return_tensors="pt").input_ids
    torch.manual_seed(0)
    out = model.generate(ids, max_new_tokens=40, do_sample=True, temperature=0.7, top_k=20, eos_token_id=tok.eos_token_id)
    print(tok.decode(out[0]))

# %% [markdown]
# **想一想**：生成的句子幾乎就是 README 原文。這代表模型很聰明嗎？（提示：約 420 行資料、126 萬參數、20 個 epoch。）

# %% [markdown]
# ## 第 4 題：斷點續訓
# 在 3 個 epoch 的訓練中，於第 50 步「中斷」：存下模型與 optimizer 的 state_dict，建一個**全新的**模型與 optimizer 載入，
# 從第 50 步接著訓練。接續後的 loss 序列應該跟一口氣訓練完的**完全相同**。
# 再試試看：如果只存模型、不存 optimizer，結果還會一樣嗎？

# %%
def fresh():
    setup_seed(0)
    m = MiniMindForCausalLM(MiniMindConfig(hidden_size=128, num_hidden_layers=2))
    return m, torch.optim.AdamW(m.parameters(), lr=3e-3)

m_full, o_full = fresh()
full = train(m_full, o_full, epochs=3, log=False)

m1, o1 = fresh()
part1 = train(m1, o1, epochs=3, stop_at=50, log=False)
# >>> TODO(4)
#LAB ckpt = ...
#LAB m2, o2 = fresh()
#LAB ...
#LAB part2 = ...
ckpt = {"model": copy.deepcopy(m1.state_dict()), "optimizer": copy.deepcopy(o1.state_dict()), "step": 50}
m2, o2 = fresh()
m2.load_state_dict(ckpt["model"]); o2.load_state_dict(ckpt["optimizer"])
part2 = train(m2, o2, epochs=3, start_step=ckpt["step"], log=False)
# <<<
resumed = part1 + part2
print("步數：", len(full), len(resumed), "；最大差異：", max(abs(a - b) for a, b in zip(full, resumed)))
assert len(full) == len(resumed) and max(abs(a - b) for a, b in zip(full, resumed)) < 1e-4

m3, o3 = fresh()
m3.load_state_dict(ckpt["model"])                          # 只恢復模型，optimizer 是全新的
part3 = train(m3, o3, epochs=3, start_step=50, log=False)
print("不恢復 optimizer 時，接續後前 5 步的差異：", [round(a - b, 4) for a, b in zip(full[50:55], part3[:5])])

# %% [markdown]
# ## 第 5 題：用 6ND 估算
# (a) 我們第 3 題的訓練：N 約 126 萬，D = 實際看過的 token 位置數（含 padding）。算出 6ND。
# (b) MiniMind 預設設定：N = 63.9M，若 D = 10 億個 token，需要多少 FLOPs？
#     假設 GPU 實際只發揮 30 TFLOPS，要跑幾小時？（只是粗估，真實時間還受資料讀取、padding、通訊等影響。）

# %%
# >>> TODO(5)
#LAB C_small = ...
#LAB C_big = ...
#LAB hours = ...
N_small = sum(p.numel() for p in model.parameters())
D_small = 20 * len(ds) * 64
C_small = 6 * N_small * D_small
C_big = 6 * 63.9e6 * 1e9
hours = C_big / 30e12 / 3600
# <<<
print(f"(a) 6ND ≈ {C_small:.2e} FLOPs")
print(f"(b) 6ND ≈ {C_big:.2e} FLOPs，以 30 TFLOPS 計約 {hours:.1f} 小時")
