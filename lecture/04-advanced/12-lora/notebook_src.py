# %% [markdown]
# # 第 12 課 Lab：LoRA 低秩微調
#
# 搭配講義 `lecture.pdf`。CPU 即可（第 3 題約 40 秒）。直接使用 repo 裡的 `model/model_lora.py`。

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

import json, copy, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import LoRA, apply_lora, save_lora, load_lora, merge_lora
from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import setup_seed
tok = AutoTokenizer.from_pretrained("model")
os.makedirs("_lab_tmp", exist_ok=True)

# %% [markdown]
# ## 第 1 題：套用 LoRA，清點參數
# 對預設大小的 MiniMind 呼叫 `apply_lora(model, rank=16)`。
# (a) 列出被掛上 LoRA 的模組名稱，共幾個？為什麼是這幾個？
# (b) LoRA 參數共幾個、佔總參數幾 %？先用公式算，再用程式數。
# (c) 套用前後，同一個輸入的 logits 有沒有改變？

# %%
setup_seed(0)
model = MiniMindForCausalLM(MiniMindConfig()).eval()
x = torch.randint(0, 6400, (1, 16))
with torch.no_grad():
    before = model(x).logits
apply_lora(model, rank=16)
# >>> TODO(1)
#LAB names = ...
#LAB formula = ...
#LAB counted = ...
names = [n for n, m in model.named_modules() if hasattr(m, "lora")]
formula = 16 * 16 * (768 + 768)
counted = sum(p.numel() for n, p in model.named_parameters() if "lora" in n)
# <<<
total = sum(p.numel() for p in model.parameters())
print(len(names), "個：", names[:4], "...")
print(f"公式 {formula:,}，實際 {counted:,}，佔 {counted/total:.2%}")
with torch.no_grad():
    print("套用前後 logits 最大差異：", (model(x).logits - before).abs().max().item())
assert formula == counted

# %% [markdown]
# ## 第 2 題：初始化的兩個性質
# 用一個獨立的 `LoRA(32, 32, rank=4)` 做實驗，loss 隨便取 `out.pow(2).sum()`：
# (a) 預設初始化（A 隨機、B 為 0）：輸出是不是全 0？backward 後 A、B 哪個有梯度？
# (b) 把 A 也設成 0：A、B 的梯度是多少？

# %%
xin = torch.randn(5, 32)
for label in ["A 隨機、B=0", "A=0、B=0"]:
    lora = LoRA(32, 32, rank=4)
    if label == "A=0、B=0":
        with torch.no_grad(): lora.A.weight.zero_()
    # >>> TODO(2)
    #LAB ...
    out = lora(xin)
    (out + xin).pow(2).sum().backward()       # 加上 xin 模擬「主路徑 + 旁路」
    gA, gB = lora.A.weight.grad.norm().item(), lora.B.weight.grad.norm().item()
    # <<<
    print(f"{label}：輸出最大值 {out.abs().max().item():.1f}，A 的梯度 {gA:.3f}，B 的梯度 {gB:.3f}")

# %% [markdown]
# **想一想**：第一種情況 A 這一步沒有梯度，但 B 有。更新一步之後 B 就不是 0 了，下一步 A 會不會有梯度？

# %% [markdown]
# ## 第 3 題：迷你 LoRA 微調
# 步驟：
# 1. 用 SFT 從零訓練一個小模型，學會「身分 A」與 4 題常識（基底模型）。
# 2. 凍結基底，套上 rank 8 的 LoRA，教它新的身分 B。做兩種版本：
#    (a) LoRA 資料**只有**身分 B (b) 身分 B **加上**原本的常識題。
# 3. 比較兩者對身分與常識的回答；並驗證基底模型的權重完全沒變。
#
# 提示詞去掉空的思考標籤（理由見第 11 課 lab 第 4 題）。

# %%
qs = ["你是谁？", "你叫什么名字？", "介绍一下你自己", "请问你是？"]
A_ans, B_ans = "我是小晶，一个迷你语言模型。", "我是北京的蓝色语言模型。"
facts = [("1加1等于多少？", "1加1等于2。"), ("天空是什么颜色？", "天空通常是蓝色的。"),
         ("水的化学式是什么？", "水的化学式是H2O。"), ("中国的首都是哪里？", "中国的首都是北京。")]
conv = lambda q, a: {"conversations": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
write_jsonl("_lab_tmp/base.jsonl", ([conv(q, A_ans) for q in qs] + [conv(q, a) for q, a in facts]) * 8)
write_jsonl("_lab_tmp/lora_only_B.jsonl", [conv(q, B_ans) for q in qs] * 16)
write_jsonl("_lab_tmp/lora_mixed.jsonl", ([conv(q, B_ans) for q in qs] + [conv(q, a) for q, a in facts]) * 8)

def fit(m, path, params, epochs, lr):
    ds = SFTDataset(path, tok, max_length=64)
    opt = torch.optim.AdamW(params, lr=lr)
    for _ in range(epochs):
        for xb, yb in DataLoader(ds, batch_size=16, shuffle=True):
            loss = m(xb, labels=yb).loss
            loss.backward(); opt.step(); opt.zero_grad()
    return loss.item()

def ask(m, q):
    p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ids = tok(p.replace("<think>\n\n</think>\n\n", ""), return_tensors="pt").input_ids
    out = m.generate(ids, max_new_tokens=30, do_sample=False, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

tiny = lambda: MiniMindForCausalLM(MiniMindConfig(hidden_size=128, num_hidden_layers=2))
setup_seed(0)
base = tiny()
print("基底 SFT loss：", round(fit(base, "_lab_tmp/base.jsonl", base.parameters(), 15, 3e-3), 3))
base_sd = copy.deepcopy(base.state_dict())
base.eval()
print("基底模型：", [ask(base, q) for q in ["你是谁？", "天空是什么颜色？"]])

results = {}
for name, path in [("只用 B", "_lab_tmp/lora_only_B.jsonl"), ("B + 常識", "_lab_tmp/lora_mixed.jsonl")]:
    m = tiny(); m.load_state_dict(base_sd)
    # >>> TODO(3)
    #LAB ...
    apply_lora(m, rank=8)
    for n, p in m.named_parameters():
        p.requires_grad = "lora" in n
    lora_params = [p for n, p in m.named_parameters() if "lora" in n]
    setup_seed(1)
    loss = fit(m, path, lora_params, 30, 3e-3)
    # <<<
    m.eval()
    results[name] = m
    print(f"\n=== LoRA 資料：{name}（LoRA 參數 {sum(p.numel() for p in lora_params):,}，loss {loss:.3f}）===")
    for q in ["你是谁？", "你叫什么名字？", "水的化学式是什么？", "天空是什么颜色？", "中国的首都是哪里？"]:
        print(f"  {q} → {ask(m, q)}")
    unchanged = all(torch.equal(base_sd[k], v) for k, v in m.state_dict().items() if k in base_sd)
    print("  基底權重完全沒變：", unchanged)

# %% [markdown]
# ## 第 4 題：存檔與合併
# 對「B + 常識」那個模型：
# (a) 用 `save_lora` 存檔，比較它跟整個基底模型 `state_dict` 的檔案大小。
# (b) 用 `merge_lora` 合併成一般權重，載入一個**沒有 LoRA** 的新模型，比較它跟 LoRA 模型的 logits。

# %%
m = results["B + 常識"]
save_lora(m, "_lab_tmp/lora_B.pth")
torch.save(base_sd, "_lab_tmp/base.pth")
print(f"LoRA 檔 {os.path.getsize('_lab_tmp/lora_B.pth')/1024:.0f} KB；基底模型檔 {os.path.getsize('_lab_tmp/base.pth')/1024:.0f} KB")
# >>> TODO(4)
#LAB ...
merge_lora(m, "_lab_tmp/lora_B.pth", "_lab_tmp/merged.pth")
merged = tiny()
merged.load_state_dict(torch.load("_lab_tmp/merged.pth"), strict=False)
merged = merged.float().eval()
# <<<
ids = torch.randint(0, 6400, (1, 20))
with torch.no_grad():
    diff = (m(ids).logits - merged(ids).logits).abs().max().item()
print("合併模型 vs LoRA 模型 logits 最大差異：", diff, "（merge 時權重存成 float16，有一點捨入誤差）")
print("合併模型回答：", ask(merged, "你是谁？"))

# %% [markdown]
# ## 第 5 題：BA 的秩
# 取第 0 層 `q_proj` 的 LoRA，算出 `ΔW = scaling · B @ A`（shape 應該跟 `q_proj.weight` 一樣），
# 用 `torch.linalg.matrix_rank` 驗證它的秩不超過 r = 8。對照：`q_proj.weight` 本身的秩是多少？

# %%
q = m.model.layers[0].self_attn.q_proj
# >>> TODO(5)
#LAB delta = ...
delta = (q.lora.B.weight @ q.lora.A.weight) * q.lora.scaling
# <<<
print("ΔW shape", tuple(delta.shape), "；秩", torch.linalg.matrix_rank(delta).item(),
      "；原本 W 的秩", torch.linalg.matrix_rank(q.weight).item())
assert delta.shape == q.weight.shape and torch.linalg.matrix_rank(delta).item() <= 8
