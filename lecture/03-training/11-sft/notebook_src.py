# %% [markdown]
# # 第 11 課 Lab：SFT 監督式微調
#
# 搭配講義 `lecture.pdf`。CPU 即可（第 4 題約 15 秒）。直接使用 repo 裡真正的 `SFTDataset`。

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

import json, random, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import setup_seed
tok = AutoTokenizer.from_pretrained("model")
os.makedirs("_lab_tmp", exist_ok=True)

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def show(x, y):
    """把有 label 的 token 用 [ ] 括起來，padding 略過"""
    return "".join(f"[{tok.decode([a])}]" if b != -100 else tok.decode([a])
                   for a, b in zip(x.tolist(), y.tolist()) if a != tok.pad_token_id)

# %% [markdown]
# ## 第 1 題：各種對話的模板
# 印出下面四段對話套用模板後的字串（`add_generation_prompt=False`，因為是完整的訓練資料）。
# 找出：思考內容放在哪裡？工具的回傳結果是用哪個角色包起來的？

# %%
calc_tool = [{"type": "function", "function": {"name": "calc", "description": "計算數學式",
              "parameters": {"type": "object", "properties": {"e": {"type": "string"}}}}}]
convs = {
    "單輪": [{"role": "user", "content": "你是誰？"}, {"role": "assistant", "content": "我是小晶。"}],
    "多輪": [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"},
             {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A2"}],
    "思考": [{"role": "user", "content": "1+1?"}, {"role": "assistant", "content": "2", "reasoning_content": "一加一"}],
    "工具": [{"role": "system", "content": "", "tools": json.dumps(calc_tool, ensure_ascii=False)},
             {"role": "user", "content": "256*37 是多少"},
             {"role": "assistant", "content": "", "tool_calls": json.dumps([{"name": "calc", "arguments": {"e": "256*37"}}])},
             {"role": "tool", "content": "9472"},
             {"role": "assistant", "content": "等於 9472。"}],
}
for name, c in convs.items():
    msgs = [dict(m) for m in c]
    tools = None
    for m in msgs:
        if m.get("tools"): tools = json.loads(m["tools"])
        if isinstance(m.get("tool_calls"), str): m["tool_calls"] = json.loads(m["tool_calls"])
    # >>> TODO(1)
    #LAB text = ...
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, tools=tools)
    # <<<
    print(f"===== {name} =====\n{text[-400:]}")

# %% [markdown]
# ## 第 2 題：哪些 token 算 loss
# 把第 1 題的四段對話寫成 jsonl，用 `SFTDataset(max_length=320)` 讀入，用 `show()` 印出每筆（有 label 的 token 會被 [ ] 括起來）。
# 然後驗證三件事：(a) user 的內容沒有 label (b) 每段 assistant 結尾的 `<|im_end|>` 有 label (c) 工具回傳的 9472 那一段沒有 label。

# %%
write_jsonl("_lab_tmp/sft_demo.jsonl", [{"conversations": c} for c in convs.values()])
ds = SFTDataset("_lab_tmp/sft_demo.jsonl", tok, max_length=320)
print("bos_id =", ds.bos_id, "=", repr(tok.decode(ds.bos_id)), "；eos_id =", ds.eos_id, "=", repr(tok.decode(ds.eos_id)))
setup_seed(1)
for i in range(len(ds)):
    x, y = ds[i]
    print(f"--- 第 {i} 筆，算 loss 的 token 比例 {(y != -100).float().sum() / (x != 0).float().sum():.0%} ---")
    print(show(x, y)[-300:])

# >>> TODO(2)
#LAB ...
x, y = ds[1]                                            # 多輪
labeled = tok.decode([a for a, b in zip(x.tolist(), y.tolist()) if b != -100])
assert "Q1" not in labeled and "Q2" not in labeled
assert labeled.count("<|im_end|>") == 2
x, y = ds[3]                                            # 工具
tool_resp_pos = [i for i in range(len(x)) if tok.decode(x[i:i + 3]).startswith("<tool_response>")]
assert tool_resp_pos and all(y[p] == -100 for p in range(tool_resp_pos[0], tool_resp_pos[0] + 8))
# <<<
print("第 2 題 OK")

# %% [markdown]
# ## 第 3 題：隨機的前後處理
# 同一筆資料（第 0 筆，單輪）連續取 10 次，統計：有幾次被加上 system prompt？有幾次保留了空的 `<think></think>`？
# 對照講義：應該大約是 20% 與 20%。（取 10 次會有誤差，可以改成 1000 次看看。）

# %%
random.seed(0)
n, with_sys, with_think = 1000, 0, 0
for _ in range(n):
    x, _ = ds[0]
    text = tok.decode(x[x != tok.pad_token_id])
    # >>> TODO(3)
    #LAB ...
    with_sys += text.startswith("<|im_start|>system")
    with_think += "<think>" in text
    # <<<
print(f"加上 system：{with_sys/n:.0%}；保留空的思考標籤：{with_think/n:.0%}")

# %% [markdown]
# ## 第 4 題：迷你 SFT，以及「格式不一致」
# 12 段對話（8 種問法問身分、4 題常識），各重複 8 次，從零訓練一個 1.26M 參數的小 MiniMind。
# 訓練完，對**訓練資料裡一模一樣的問題**，比較兩種提示：
# (a) 模板預設（結尾含空的 `<think></think>`）(b) 把空標籤刪掉。哪一種答得好？為什麼？

# %%
qs = ["你是谁？", "你叫什么名字？", "介绍一下你自己", "你是哪个模型？", "请问你是？", "你的名字是什么", "你好，你是谁", "自我介绍一下"]
A = "我是小晶，一个由 IC 工程师从零训练的迷你语言模型。"
facts = [("1加1等于多少？", "1加1等于2。"), ("天空是什么颜色？", "天空通常是蓝色的。"),
         ("水的化学式是什么？", "水的化学式是H2O。"), ("中国的首都是哪里？", "中国的首都是北京。")]
rows = [{"conversations": [{"role": "user", "content": q}, {"role": "assistant", "content": A}]} for q in qs] + \
       [{"conversations": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]} for q, a in facts]
write_jsonl("_lab_tmp/sft_identity.jsonl", rows * 8)
train_ds = SFTDataset("_lab_tmp/sft_identity.jsonl", tok, max_length=96)

setup_seed(0)
model = MiniMindForCausalLM(MiniMindConfig(hidden_size=128, num_hidden_layers=2))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for epoch in range(15):
    for x, y in DataLoader(train_ds, batch_size=16, shuffle=True):
        # >>> TODO(4)
        #LAB ...
        loss = model(x, labels=y).loss
        loss.backward(); opt.step(); opt.zero_grad()
        # <<<
print("最後 loss：", round(loss.item(), 3))

model.eval()
for q in ["水的化学式是什么？", "天空是什么颜色？", "中国的首都是哪里？", "你是谁？", "我想知道你是谁"]:
    prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    for label, p in [("含空 think", prompt), ("不含     ", prompt.replace("<think>\n\n</think>\n\n", ""))]:
        ids = tok(p, return_tensors="pt").input_ids
        out = model.generate(ids, max_new_tokens=30, do_sample=False, eos_token_id=tok.eos_token_id)
        print(f"{q}（{label}）→ {tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)[:40]!r}")

# %% [markdown]
# **想一想**：
# 1. 「我想知道你是谁」不在訓練資料裡，模型也答對了身分。這代表它真的理解問題了嗎？試試看問一個完全無關的問題（例如「今天天氣如何」）。
# 2. 為什麼「含空 think」的格式答不好？（提示：`post_processing_chat` 以 80% 機率刪掉空標籤。每次取樣都重抽，15 個 epoch 裡兩種格式各出現大約幾次？比例是多少？）
# 3. 真正的 MiniMind 為什麼不會有這個問題？
