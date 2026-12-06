# %% [markdown]
# # 第 14 課 Lab：DPO 直接偏好優化
#
# 搭配講義 `lecture.pdf`。CPU 即可（第 5 題約 20 秒）。直接使用 `trainer/train_dpo.py` 的函式與 `DPODataset`。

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

import json, copy, math, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import SFTDataset, DPODataset
from trainer.train_dpo import logits_to_log_probs, dpo_loss
from trainer.trainer_utils import setup_seed
tok = AutoTokenizer.from_pretrained("model")
os.makedirs("_lab_tmp", exist_ok=True)

# %% [markdown]
# ## 第 1 題：Bradley–Terry
# 兩個回答的分數差 r_w − r_l 分別是 -2、0、0.5、2、5 時，偏好 y_w 的機率 σ(r_w − r_l) 是多少？

# %%
for diff in [-2, 0, 0.5, 2, 5]:
    # >>> TODO(1)
    #LAB p = ...
    p = torch.sigmoid(torch.tensor(float(diff))).item()
    # <<<
    print(f"分數差 {diff:>4}：P(y_w 勝) = {p:.3f}")

# %% [markdown]
# ## 第 2 題：手寫兩個函式，跟 MiniMind 比對
# (a) `my_log_probs(logits, labels)`：每個位置取出 labels 那個 token 的 log 機率，輸出 `(B, T)`。
# (b) `my_dpo_loss(ref_lp, pol_lp, mask, beta)`：batch 前半是 chosen、後半是 rejected，依講義公式算 loss。

# %%
def my_log_probs(logits, labels):
    # >>> TODO(2a)
    #LAB ...
    return F.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    # <<<

def my_dpo_loss(ref_lp, pol_lp, mask, beta):
    # >>> TODO(2b)
    #LAB ...
    ref = (ref_lp * mask).sum(1); pol = (pol_lp * mask).sum(1)
    h = ref.shape[0] // 2
    logits = (pol[:h] - pol[h:]) - (ref[:h] - ref[h:])
    return -F.logsigmoid(beta * logits).mean()
    # <<<

torch.manual_seed(0)
lg, lb = torch.randn(4, 7, 20), torch.randint(0, 20, (4, 7))
assert torch.allclose(my_log_probs(lg, lb), logits_to_log_probs(lg, lb), atol=1e-6)
ref_lp, pol_lp, mask = torch.randn(4, 7), torch.randn(4, 7), torch.randint(0, 2, (4, 7)).float()
print(my_dpo_loss(ref_lp, pol_lp, mask, 0.1).item(), dpo_loss(ref_lp, pol_lp, mask, beta=0.1).item())
assert torch.allclose(my_dpo_loss(ref_lp, pol_lp, mask, 0.1), dpo_loss(ref_lp, pol_lp, mask, beta=0.1))
print("第 2 題 OK")

# %% [markdown]
# ## 第 3 題：起始 loss = ln 2
# 模型與參考模型完全相同時（例如剛開始訓練），DPO loss 應該剛好是 ln 2 ≈ 0.693，跟 β 無關。驗證之（β 試 0.1 與 0.5）。

# %%
same = torch.randn(4, 7)
for beta in [0.1, 0.5]:
    # >>> TODO(3)
    #LAB l = ...
    l = dpo_loss(same, same, mask, beta=beta)
    # <<<
    print(f"β={beta}：loss = {l.item():.4f}，ln 2 = {math.log(2):.4f}")

# %% [markdown]
# ## 第 4 題：DPODataset 的錯位與 mask
# 建一組偏好對，用 `DPODataset(max_length=64)` 讀入，檢查：
# (a) `x_chosen` 與 `y_chosen` 是不是錯開一格的同一段序列？
# (b) `mask_chosen` 為 1 的位置，對應的 `y_chosen` token 解碼出來是什麼？（應該是 assistant 的回答與結尾記號）

# %%
conv = lambda q, a: [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
qs = [("天空是什么颜色？", "天空通常是蓝色的。", "天空是绿色的。"),
      ("水的化学式是什么？", "水的化学式是H2O。", "水的化学式是CO2。"),
      ("中国的首都是哪里？", "中国的首都是北京。", "中国的首都是上海。"),
      ("1加1等于多少？", "1加1等于2。", "1加1等于3。")]
with open("_lab_tmp/dpo_tiny.jsonl", "w", encoding="utf-8") as f:
    f.write("\n".join(json.dumps({"chosen": conv(q, g), "rejected": conv(q, b)}, ensure_ascii=False) for q, g, b in qs * 8))
dds = DPODataset("_lab_tmp/dpo_tiny.jsonl", tok, max_length=64)
s = dds[0]
# >>> TODO(4)
#LAB shifted = ...
#LAB answer = ...
shifted = torch.equal(s["x_chosen"][1:], s["y_chosen"][:-1])
answer = tok.decode(s["y_chosen"][s["mask_chosen"].bool()])
# <<<
print("錯開一格：", shifted, "；mask 對應的內容：", repr(answer))
assert shifted and "蓝色" in answer

# %% [markdown]
# ## 第 5 題：迷你 DPO
# 1. SFT：4 個問題各有一個正確、一個錯誤答案，**各占一半**。訓練後 greedy 生成，看模型選了哪個。
# 2. 複製一份當參考模型（凍結）。
# 3. 用第 4 題的偏好對做 DPO（照 `train_dpo.py` 第 63–83 行：chosen 與 rejected 接在 batch 裡、參考模型在 no_grad 下算）。
#    為了幾秒內看到效果，學習率用 1e-4、β = 0.1。
# 4. 再 greedy 生成一次，並印出 chosen / rejected 的隱式獎勵差。

# %%
sft_rows = [json.dumps({"conversations": conv(q, a)}, ensure_ascii=False) for q, g, b in qs for a in (g, b)] * 8
with open("_lab_tmp/sft_mixed.jsonl", "w", encoding="utf-8") as f:
    f.write("\n".join(sft_rows))

def ask(m, q):
    p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ids = tok(p.replace("<think>\n\n</think>\n\n", ""), return_tensors="pt").input_ids
    out = m.generate(ids, max_new_tokens=20, do_sample=False, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

setup_seed(0)
model = MiniMindForCausalLM(MiniMindConfig(hidden_size=128, num_hidden_layers=2))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for _ in range(15):
    for x, y in DataLoader(SFTDataset("_lab_tmp/sft_mixed.jsonl", tok, max_length=64), batch_size=16, shuffle=True):
        model(x, labels=y).loss.backward(); opt.step(); opt.zero_grad()
model.eval(); print("SFT 之後：", [ask(model, q) for q, _, _ in qs]); model.train()

ref_model = copy.deepcopy(model).eval().requires_grad_(False)

def margin(m):
    """所有偏好對的平均隱式獎勵差：β[(π_c-π_r)-(ref_c-ref_r)]，β=0.1"""
    b = next(iter(DataLoader(dds, batch_size=len(dds))))
    x = torch.cat([b["x_chosen"], b["x_rejected"]]); y = torch.cat([b["y_chosen"], b["y_rejected"]])
    mk = torch.cat([b["mask_chosen"], b["mask_rejected"]]).float()
    with torch.no_grad():
        pol = (logits_to_log_probs(m(x).logits, y) * mk).sum(1)
        ref = (logits_to_log_probs(ref_model(x).logits, y) * mk).sum(1)
    h = len(dds)
    return (0.1 * ((pol[:h] - pol[h:]) - (ref[:h] - ref[h:]))).mean().item()

print("DPO 前的隱式獎勵差：", round(margin(model), 3))
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
for epoch in range(10):
    for batch in DataLoader(dds, batch_size=8, shuffle=True):
        # >>> TODO(5)
        #LAB ...
        x = torch.cat([batch["x_chosen"], batch["x_rejected"]])
        y = torch.cat([batch["y_chosen"], batch["y_rejected"]])
        mk = torch.cat([batch["mask_chosen"], batch["mask_rejected"]])
        with torch.no_grad():
            ref_lp = logits_to_log_probs(ref_model(x).logits, y)
        pol_lp = logits_to_log_probs(model(x).logits, y)
        loss = dpo_loss(ref_lp, pol_lp, mk, beta=0.1)
        loss.backward(); opt.step(); opt.zero_grad()
        # <<<
    if epoch in (0, 9):
        print(f"epoch {epoch}：DPO loss {loss.item():.3f}")
print("DPO 後的隱式獎勵差：", round(margin(model), 3))
model.eval(); print("DPO 之後：", [ask(model, q) for q, _, _ in qs])

# %% [markdown]
# **想一想**：把 DPO 的學習率改成 MiniMind 的預設 4e-8，10 個 epoch 之後隱式獎勵差有多少？
# 這說明了真實的 DPO 通常需要多少資料與步數？
