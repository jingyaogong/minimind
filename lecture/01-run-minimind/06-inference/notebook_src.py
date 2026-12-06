# %% [markdown]
# # 第 6 課 Lab：讓 MiniMind 開口說話
#
# 搭配講義 `lecture.pdf`。第 1–6 題只用隨機初始化的模型，CPU 即可；最後的選做格子需要 Colab 與網路。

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

import math, time, torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
tok = AutoTokenizer.from_pretrained("model")
_ = torch.manual_seed(0)

# %% [markdown]
# ## 第 1 題：對話模板
# (a) 印出單輪對話在 `open_thinking=False` 與 `True` 時的模板字串，找出兩者的差別。
# (b) 做一個兩輪的對話（user、assistant、user），印出模板，觀察**歷史裡的 assistant 回覆**長什麼樣子。
# (c) 預訓練權重用的是 `bos_token + prompt`。這兩種輸入各有幾個 token？

# %%
msgs = [{"role": "user", "content": "為什麼天空是藍色的？"}]
# >>> TODO(1a)
#LAB off = ...
#LAB on = ...
off = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
on = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=True)
# <<<
print(repr(off)); print(repr(on))
assert off.endswith("<think>\n\n</think>\n\n") and on.endswith("<think>\n")

history = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！有什麼可以幫你？"},
           {"role": "user", "content": "介紹一下你自己"}]
# >>> TODO(1b)
#LAB multi = ...
multi = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
# <<<
print(multi)

# >>> TODO(1c)
#LAB n_chat = ...
#LAB n_pretrain = ...
n_chat = len(tok(off).input_ids)
n_pretrain = len(tok(tok.bos_token + msgs[0]["content"]).input_ids)
# <<<
print("對話模板：", n_chat, "個 token；預訓練格式：", n_pretrain, "個 token")

# %% [markdown]
# ## 第 2 題：溫度
# 給定一組固定的 logits，計算 T = 0.1, 0.5, 0.85, 1, 2, 10 時 softmax 後的機率分布，以及分布的熵
# $H = -\sum p\log p$（越大越隨機）。驗證：T 越小越接近 one-hot（熵 → 0）、T 越大越接近均勻（熵 → ln V）。

# %%
logits = torch.tensor([3.0, 2.0, 1.0, 0.5, 0.0, -1.0])
V = len(logits)
for T in [0.1, 0.5, 0.85, 1, 2, 10]:
    # >>> TODO(2)
    #LAB p = ...
    #LAB H = ...
    p = torch.softmax(logits / T, dim=-1)
    H = -(p * torch.log(p.clamp_min(1e-30))).sum()
    # <<<
    print(f"T={T:<5} 最大機率 {p.max():.3f}  熵 {H:.3f}")
print(f"均勻分布的熵 ln V = {math.log(V):.3f}")

# %% [markdown]
# ## 第 3 題：手寫 top-k / top-p，並逐 token 比對 MiniMind 的 generate
# (a) 完成 `filter_logits(logits, top_k, top_p)`：先 top-k、再 top-p，被砍掉的設成 -inf。
# (b) 完成 `my_generate`：不用 KV cache，每一步都把整段序列送進模型，取最後位置 logits，除以溫度、過濾、抽樣。
# (c) 用同一個亂數種子，你的版本和 `model.generate(use_cache=False)` 應該生成**一模一樣**的 token。

# %%
def filter_logits(logits, top_k=50, top_p=0.85):
    logits = logits.clone()
    # >>> TODO(3a)
    #LAB ...
    if top_k > 0:
        kth = torch.topk(logits, top_k).values[..., -1, None]          # 第 k 大的分數
        logits[logits < kth] = float("-inf")
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        remove_sorted = cum > top_p
        remove_sorted[..., 1:] = remove_sorted[..., :-1].clone()        # 右移一格：保留越過門檻的那一個
        remove_sorted[..., 0] = False
        remove = remove_sorted.scatter(-1, sorted_idx, remove_sorted)  # 放回原本的順序
        logits[remove] = float("-inf")
    # <<<
    return logits

# 先用講義上的例子檢查：機率 [0.5, 0.3, 0.15, 0.05]、top_p=0.85 → 只砍第 4 名
probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
kept = filter_logits(probs.log(), top_k=0, top_p=0.85)
print("保留的候選：", torch.isfinite(kept))
assert torch.isfinite(kept).tolist() == [[True, True, True, False]]

# %%
@torch.no_grad()
def my_generate(model, input_ids, max_new_tokens, temperature=0.85, top_k=50, top_p=0.85):
    for _ in range(max_new_tokens):
        # >>> TODO(3b)
        #LAB ...
        logits = model(input_ids).logits[:, -1] / temperature
        logits = filter_logits(logits, top_k, top_p)
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        input_ids = torch.cat([input_ids, nxt], dim=-1)
        # <<<
    return input_ids

model = MiniMindForCausalLM(MiniMindConfig(num_hidden_layers=2)).eval()
prompt = tok(off, return_tensors="pt").input_ids
torch.manual_seed(123); ref = model.generate(prompt, max_new_tokens=30, temperature=0.5, top_k=20, top_p=0.9, use_cache=False, eos_token_id=None)
torch.manual_seed(123); mine = my_generate(model, prompt, 30, temperature=0.5, top_k=20, top_p=0.9)
print("完全相同：", torch.equal(ref, mine))
assert torch.equal(ref, mine)
print("第 3 題 OK")

# %% [markdown]
# ## 第 4 題：重複懲罰
# 依講義：出現過的 token，正分除以 penalty、負分乘以 penalty。完成 `apply_rep_penalty`，
# 並用講義的例子檢查（penalty=1.2：3.0 → 2.5、-1.0 → -1.2，沒出現過的不變）。

# %%
def apply_rep_penalty(logits, seen_ids, penalty):
    logits = logits.clone()
    # >>> TODO(4)
    #LAB ...
    seen = torch.unique(seen_ids)
    score = logits[seen]
    logits[seen] = torch.where(score > 0, score / penalty, score * penalty)
    # <<<
    return logits

lg = torch.tensor([3.0, -1.0, 2.0, 0.5])
out = apply_rep_penalty(lg, torch.tensor([0, 1, 1]), 1.2)
print(out)
assert torch.allclose(out, torch.tensor([2.5, -1.2, 2.0, 0.5]))
print("第 4 題 OK")

# %% [markdown]
# ## 第 5 題：KV cache
# (a) greedy（`do_sample=False`）時，開與關 KV cache 生成的 token 應該完全相同。驗證之。
# (b) 用預設大小的 MiniMind，提示長度 200、生成 40 個 token，量兩者的時間。
# (c) 取出 cache，檢查每一層 K 的 shape；用講義公式算出「每個 token 的 cache 大小（float16）」，
#     再用實際 tensor 的元素數驗證。

# %%
big = MiniMindForCausalLM(MiniMindConfig()).eval()
x = torch.randint(3, 6400, (1, 200))
# >>> TODO(5a)
#LAB a = ...
#LAB b = ...
a = big.generate(x, max_new_tokens=20, do_sample=False, use_cache=True, eos_token_id=None)
b = big.generate(x, max_new_tokens=20, do_sample=False, use_cache=False, eos_token_id=None)
# <<<
assert torch.equal(a, b)
print("greedy 結果相同")

for uc in [True, False]:
    t0 = time.time()
    big.generate(x, max_new_tokens=40, do_sample=False, use_cache=uc, eos_token_id=None)
    print(f"use_cache={uc}: {time.time() - t0:.2f} 秒")

with torch.no_grad():
    cache = big(x, use_cache=True).past_key_values
print("層數：", len(cache), " 第 0 層 K 的 shape：", tuple(cache[0][0].shape))
# >>> TODO(5c)
#LAB formula_bytes = ...
#LAB actual_elems_per_token = ...
cfg = big.config
formula_bytes = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 2
actual_elems_per_token = sum(k.numel() + v.numel() for k, v in cache) / x.shape[1]
# <<<
print(f"公式：每個 token {formula_bytes} bytes；實際每個 token {actual_elems_per_token:.0f} 個數 × 2 bytes = {actual_elems_per_token*2:.0f} bytes")
assert formula_bytes == actual_elems_per_token * 2 == 12288

# %% [markdown]
# ## 第 6 題：MiniMind 就是縮小版的 Qwen3
# 照 `scripts/convert_model.py` 的 `convert_torch2transformers`，用 MiniMind 的超參數建一個 transformers 內建的
# `Qwen3ForCausalLM`，把 MiniMind 的 `state_dict` 以 `strict=True` 載入，再比對兩者的 logits。

# %%
from transformers import Qwen3Config, Qwen3ForCausalLM
c = big.config
# >>> TODO(6)
#LAB qwen = ...
#LAB ...
qwen = Qwen3ForCausalLM(Qwen3Config(
    vocab_size=c.vocab_size, hidden_size=c.hidden_size, intermediate_size=c.intermediate_size,
    num_hidden_layers=c.num_hidden_layers, num_attention_heads=c.num_attention_heads,
    num_key_value_heads=c.num_key_value_heads, head_dim=c.head_dim,
    max_position_embeddings=c.max_position_embeddings, rms_norm_eps=c.rms_norm_eps,
    rope_theta=c.rope_theta, tie_word_embeddings=c.tie_word_embeddings,
    use_sliding_window=False, sliding_window=None)).eval()
print(qwen.load_state_dict(big.state_dict(), strict=True))
# <<<
ids = torch.randint(0, 6400, (1, 50))
with torch.no_grad():
    diff = (big(ids).logits - qwen(ids).logits).abs().max().item()
print("logits 最大差異：", diff)
assert diff < 1e-4
print("第 6 題 OK")

# %% [markdown]
# ## 選做：在 Colab 下載真正的 minimind-3 跟它對話
# 把 `RUN_REAL` 改成 `True` 再執行。下載方式取自 README「快速開始」；需要網路，約數百 MB。
# 這個格子在撰寫講義的環境中沒有實際執行過，若下載網址有變動，請以 README 為準。

# %%
RUN_REAL = False
if RUN_REAL:
    from transformers import AutoModelForCausalLM
    if not os.path.exists("minimind-3"):
        subprocess.run(["git", "clone", "https://huggingface.co/jingyaogong/minimind-3"], check=True)
    real_tok = AutoTokenizer.from_pretrained("minimind-3")
    real = AutoModelForCausalLM.from_pretrained("minimind-3", trust_remote_code=True).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    real = real.to(dev)
    for q in ["為什麼天空是藍色的？", "用一句話介紹台積電"]:
        text = real_tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        ids = real_tok(text, return_tensors="pt").to(dev)
        out = real.generate(**ids, max_new_tokens=200, do_sample=True, temperature=0.85, top_p=0.95)
        print("Q:", q)
        print("A:", real_tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True), "\n")
