# %% [markdown]
# # 第 4 課 Lab：Tokenizer、Embedding 與語言模型的目標
#
# 搭配講義 `lecture.pdf`。會用到 MiniMind 的 tokenizer 和 README，Colab 上會自動下載。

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

import math, re, torch
import torch.nn.functional as F
from torch import nn
from collections import Counter
_ = torch.manual_seed(0)

# %% [markdown]
# ## 第 1 題：中文的 UTF-8 位元組
# 用 `"字串".encode("utf-8")` 看看「a」、「你」、「積」、「😀」各佔幾個位元組。
# 寫一個函式 `n_bytes(s)` 回傳字串的位元組數。

# %%
# >>> TODO(1)
#LAB def n_bytes(s):
#LAB     ...
def n_bytes(s):
    return len(s.encode("utf-8"))
# <<<
for ch in ["a", "你", "積", "😀"]:
    print(ch, list(ch.encode("utf-8")), n_bytes(ch))
assert n_bytes("你好") == 6
print("第 1 題 OK")

# %% [markdown]
# ## 第 2 題：從零實作 byte-level BPE
# 依講義第 2 節的演算法完成兩個函式：
# - `get_pair_counts(ids)`：回傳所有相鄰對出現的次數（`Counter`）
# - `merge(ids, pair, new_id)`：把序列中所有的 `pair` 換成 `new_id`
#
# 然後在一小段文字上訓練 20 次合併，並確認 encode → decode 能還原。

# %%
def get_pair_counts(ids):
    # >>> TODO(2a)
    #LAB ...
    return Counter(zip(ids, ids[1:]))
    # <<<

def merge(ids, pair, new_id):
    # >>> TODO(2b): 從左到右掃描，遇到 pair 就換成 new_id 並跳過兩個
    #LAB ...
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return out
    # <<<

# 先用講義上的例子驗證（用字元當 token 方便看）
seq = list("aaabdaaabac")
p = get_pair_counts(seq).most_common(1)[0][0]
print("最常見的一對：", p)
assert p == ("a", "a") and merge(seq, p, "Z") == list("ZabdZabac")

# %%
def train_bpe(text, num_merges):
    ids = list(text.encode("utf-8"))          # 起點：256 種位元組
    merges = {}                               # (a, b) -> 新編號
    for k in range(num_merges):
        counts = get_pair_counts(ids)
        pair = counts.most_common(1)[0][0]
        new_id = 256 + k
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
    return merges

def encode(text, merges):
    ids = list(text.encode("utf-8"))
    for pair, new_id in merges.items():       # 依訓練時的順序套用
        ids = merge(ids, pair, new_id)
    return ids

def decode(ids, merges):
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

corpus = "晶片設計晶片驗證晶片製造，晶圓代工廠生產晶片。設計與驗證是晶片開發的核心。" * 3
merges = train_bpe(corpus, 20)
ids = encode("晶片設計", merges)
print("原始位元組數：", n_bytes("晶片設計"), " BPE 後 token 數：", len(ids), ids)
assert decode(ids, merges) == "晶片設計"
print("第 2 題 OK")

# %% [markdown]
# ## 第 3 題：MiniMind 的 tokenizer
# (a) 載入 `model/` 裡的 tokenizer，印出詞表大小和三個特殊 token 的編號。
# (b) 比較同一句話的簡體與繁體版本各需要幾個 token。
# (c) 看看一句對話被 chat template 包成什麼樣子。

# %%
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("model")
print("詞表大小：", len(tok))
for t in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]:
    print(t, tok.convert_tokens_to_ids(t))

# >>> TODO(3b): 用 tok(s, add_special_tokens=False).input_ids 算 token 數
#LAB ...
for s in ["台积电的晶片设计很强", "台積電的晶片設計很強"]:
    ids = tok(s, add_special_tokens=False).input_ids
    print(f"{s}：{len(ids)} 個 token，{len(s)/len(ids):.2f} 字/token")
# <<<

print(tok.apply_chat_template([{"role": "user", "content": "你好"}], tokenize=False, add_generation_prompt=True))

# %% [markdown]
# ## 第 4 題：Embedding = one-hot 乘矩陣
# 建立 `nn.Embedding(V=10, C=4)`。對 `ids = [3, 7, 3]`，分別用 (a) `emb(ids)` (b) `F.one_hot` 乘上 `emb.weight` 兩種方法算，確認相同。

# %%
emb = nn.Embedding(10, 4)
ids = torch.tensor([3, 7, 3])
# >>> TODO(4)
#LAB a = ...
#LAB b = ...
a = emb(ids)
b = F.one_hot(ids, num_classes=10).float() @ emb.weight
# <<<
assert torch.allclose(a, b)
print(a)
print("第 4 題 OK（注意第 0 列和第 2 列一樣——同一個 token 查到同一個向量）")

# %% [markdown]
# ## 第 5 題：手算交叉熵
# 給定 logits `(T=3, V=5)` 和答案，用 softmax 和 log 自己算平均交叉熵，跟 `F.cross_entropy` 比對。
# 再把第 2 個答案改成 -100，用 `ignore_index=-100` 算一次，確認它真的被跳過。

# %%
logits = torch.tensor([[2.0, 0.5, 0.1, -1.0, 0.0],
                       [0.1, 0.1, 3.0, 0.2, 0.1],
                       [1.0, 1.0, 1.0, 1.0, 1.0]])
target = torch.tensor([0, 2, 4])
# >>> TODO(5a)
#LAB mine = ...
probs = torch.softmax(logits, dim=-1)
mine = -torch.log(probs[torch.arange(3), target]).mean()
# <<<
assert torch.allclose(mine, F.cross_entropy(logits, target))
print("交叉熵：", mine.item(), " 第 3 個位置全部分數一樣，它的 loss =", -math.log(1 / 5))

t2 = torch.tensor([0, -100, 4])
# >>> TODO(5b): 只用第 0、2 個位置手算，再跟 ignore_index 版比較
#LAB mine2 = ...
mine2 = -torch.log(probs[[0, 2], [0, 4]]).mean()
# <<<
assert torch.allclose(mine2, F.cross_entropy(logits, t2, ignore_index=-100))
print("第 5 題 OK")

# %% [markdown]
# ## 第 6 題：隨機 MiniMind 的 loss ≈ ln(6400)
# 建立一個**還沒訓練**的 MiniMind（縮小成 2 層加快速度），把一段文字 tokenize 後丟進去，
# 傳 `labels=input_ids` 讓模型自己算 loss（就是講義第 254–257 行）。跟 ln(6400) 比較。
# 再用 `logits` 和錯開一格的 labels，自己算一次 loss 驗證。

# %%
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
model = MiniMindForCausalLM(MiniMindConfig(num_hidden_layers=2)).eval()
text = "MiniMind 是一个从零开始训练的小型语言模型，可以在个人显卡上完成训练。"
input_ids = torch.tensor([[tok.bos_token_id] + tok(text, add_special_tokens=False).input_ids])
with torch.no_grad():
    out = model(input_ids, labels=input_ids)
print("logits shape：", tuple(out.logits.shape))
print(f"模型算的 loss = {out.loss.item():.3f}，ln(6400) = {math.log(6400):.3f}")

# >>> TODO(6)
#LAB my_loss = ...
my_loss = F.cross_entropy(out.logits[0, :-1], input_ids[0, 1:])
# <<<
assert torch.allclose(my_loss, out.loss, atol=1e-4)
print("第 6 題 OK")

# %% [markdown]
# ## 第 7 題：訓練一個 bigram 語言模型
# 語料用 MiniMind 的 `README.md`（去掉程式碼和表格）。為了簡單，這裡用**字元級**的 tokenizer：每個不同的字元一個編號。
# 第 5 課的 mini GPT 也會用同一份資料，方便比較。

# %%
def load_corpus():
    t = open("README.md", encoding="utf-8").read()
    t = re.sub(r"```.*?```", "", t, flags=re.S)
    lines = [l for l in t.splitlines() if l.strip() and not l.lstrip().startswith(("|", "<", "!", "[", "#"))]
    return "\n".join(lines)

text = load_corpus()
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text])
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"語料 {len(text)} 字，字元詞表大小 V = {V}")

def get_batch(split, B=32, T=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i:i + T] for i in ix])
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])     # 錯開一格
    return x, y

class Bigram(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.table = nn.Embedding(V, V)
    def forward(self, idx, targets=None):
        logits = self.table(idx)                          # (B, T, V)
        loss = None
        if targets is not None:
            # >>> TODO(7a): 用 F.cross_entropy 算 loss（記得把 (B,T,V) 攤平成 (B*T, V)）
            #LAB loss = ...
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            # <<<
        return logits, loss

@torch.no_grad()
def generate(model, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        # >>> TODO(7b): 取最後一個位置的 logits → softmax → torch.multinomial 抽樣 → 接到 idx 後面
        #LAB ...
        logits, _ = model(idx)
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, nxt], dim=1)
        # <<<
    return idx

model = Bigram(V)
_, loss0 = model(*get_batch("train"))
print(f"訓練前 loss = {loss0.item():.3f}，ln(V) = {math.log(V):.3f}")

opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
for step in range(3000):
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    loss.backward(); opt.step(); opt.zero_grad()
    if step % 500 == 0 or step == 2999:
        with torch.no_grad():
            vl = model(*get_batch("val", B=256))[1].item()
        print(f"step {step:4d}  train {loss.item():.3f}  val {vl:.3f}")

# 為什麼訓練前的 loss 比 ln(V) 高一些？nn.Embedding 預設用標準差 1 的亂數初始化，
# 每個字的分數差異不小，softmax 後並不是均勻分布。把初始值縮小，loss 就會很接近 ln(V)：
tmp = Bigram(V)
nn.init.normal_(tmp.table.weight, std=0.02)
print(f"初始值縮小後的 loss = {tmp(*get_batch('train'))[1].item():.3f}")

start = torch.tensor([[stoi["模"]]])
print(''.join(itos[i] for i in generate(model, start, 150)[0].tolist()))

# %% [markdown]
# **觀察**：生成的文字「局部」看起來像中文（兩三個字常常是對的詞），但整句不通。
# 因為 bigram 只看前一個字。第 5 課我們要讓模型能看到前面**所有**的字。
# 記下訓練過程中**最低**的 val loss（約 3.9），第 5 課拿來比較。
#
# 另外注意 val loss 在 1500 步左右開始回升，而 train loss 還在降：模型開始「背」訓練資料，
# 而不是學到通用的規律，這叫**過擬合**。我們的語料只有三萬多字，很容易發生。
