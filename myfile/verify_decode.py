# -*- coding: utf-8 -*-
"""
阶段 4 动手实验：贪心 vs 采样（temperature / top_p / top_k）

原始命令（见阶段 4「推理与解码」动手要求）：
    python eval_llm.py --load_from ./minimind-3 --temperature 0.0  --top_p 0.95
    python eval_llm.py --load_from ./minimind-3 --temperature 1.5  --top_p 0.95
    python eval_llm.py --load_from ./minimind-3 --temperature 0.85 --top_p 1.0
    python eval_llm.py --load_from ./minimind-3 --temperature 0.85 --top_k 5

本脚本要验证的核心结论：
  1) 贪心 (do_sample=False)：每步取 argmax，100% 确定，重复跑结果一定相同。
  2) 采样 (do_sample=True)：按 softmax 概率抽 token，重复跑一般不同。
  3) temperature -> 0 时分布变尖，退化成近似贪心；
     temperature 越大分布越平，越随机。
     （注意：标题注释「temperature 极高近似贪心」是笔误，极高=更随机。）
  4) top_p = 1.0 表示不做 nucleus 截断；top_k = n 表示只保留概率前 n 的 token。

说明：eval_llm.py 只有 --temperature / --top_p，没有 --top_k，且写死 do_sample=True，
无法真正复现「贪心」；temperature=0.0 搭配 do_sample=True 在 transformers 里会直接报错。
所以本脚本直接驱动 model.generate()，把四种组合 + 真正的贪心各跑两遍做对照。
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import torch
import torch.nn.functional as F

# ============================================================
# 第 0 部分：不加载模型，先用一个玩具 logits 手撕「下一步选词」流程
# 观察点：temperature / top_k / top_p / argmax 各自在这个向量上做了什么
# ============================================================
def show(name, l):
    p = F.softmax(l, dim=-1)
    print(f"  {name:26} 分布={[f'{x:.3f}' for x in p.tolist()]}  最大候选=#{torch.argmax(p).item()}")

print("=" * 20 + " 第 0 部分：纯 logits 手撕解码 " + "=" * 20)
torch.manual_seed(0)
# 假设某一步词表只有 6 个候选，logits 越大越可能被选
logits = torch.tensor([0.1, 1.2, 2.5, 3.0, 2.0, 0.8])

show("原始 logits (temp=1)", logits)
show("temperature=0.3 (变尖)", logits / 0.3)   # 除小 -> 差距放大 -> 更接近贪心
show("temperature=1.5 (变平)", logits / 1.5)   # 除大 -> 差距缩小 -> 更随机

# --- 贪心 vs 采样：argmax 永远选 #3，multinomial 按概率乱抽 ---
print("\n  [贪心] do_sample=False (argmax)，抽 10 次：")
print("   ", "".join(str(torch.argmax(logits).item()) for _ in range(10)))

print("  [采样] do_sample=True (multinomial)，抽 10 次：")
samples = torch.multinomial(F.softmax(logits, -1), num_samples=10, replacement=True)
print("   ", "".join(str(i) for i in samples.tolist()))

# --- 手撕 top_k：只留前 k ---
def apply_top_k(l, k):
    l = l.clone()
    if k > 0:
        l[l < torch.topk(l, k)[0][-1]] = -float("inf")
    return l

# --- 手撕 top_p：按累积概率裁到 >= p 为止 ---
def apply_top_p(l, p):
    l = l.clone()
    if p < 1.0:
        sl, si = torch.sort(l, descending=True)
        mask = torch.cumsum(torch.softmax(sl, -1), -1) > p
        mask[1:], mask[0] = mask[:-1].clone(), False
        l[mask.scatter(0, si, mask)] = -float("inf")
    return l

print("\n  top_k=2 后：", [f"{x:.3f}" for x in apply_top_k(logits, 2).tolist()], "  <- 只剩前 2 个")
print("  top_p=0.7 后：", [f"{x:.3f}" for x in apply_top_p(logits, 0.7).tolist()], "  <- 累积够 0.7 就截断")

# ============================================================
# 第 1 部分：加载真实模型，跑四种参数组合（各跑两遍看确定性/多样性）
# ============================================================
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = str(ROOT / "minimind-3")
PROMPT = "用一句话解释什么是机器学习"
MAX_NEW = 24

print("\n" + "=" * 20 + " 第 1 部分：真实模型对照 " + "=" * 20)
print("加载 minimind-3 ...")
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True)
model.eval()

# 与 eval_llm.py 一样：把 prompt 包成 chat 结构
messages = [{"role": "user", "content": PROMPT}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
enc = tok(text, return_tensors="pt")
input_ids, attention_mask = enc["input_ids"], enc["attention_mask"]


def run(seed, **kw):
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            max_new_tokens=MAX_NEW, repetition_penalty=1.0,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            **kw,
        )
    return tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)


# 每个配置用两个不同 seed 各跑一遍：贪心应两次相同，采样应两次不同
configs = [
    ("贪心 do_sample=False", dict(do_sample=False, temperature=0.85, top_p=0.95)),
    ("temp=1.5 top_p=0.95",   dict(do_sample=True, temperature=1.5, top_p=0.95)),
    ("temp=0.85 top_p=1.0",   dict(do_sample=True, temperature=0.85, top_p=1.0)),
    ("temp=0.85 top_k=5",     dict(do_sample=True, temperature=0.85, top_p=1.0, top_k=5)),
    ("temp=0.85 top_k=50",    dict(do_sample=True, temperature=0.85, top_p=1.0, top_k=50)),
]

for name, kw in configs:
    a = run(42, **kw)
    b = run(2024, **kw)
    same = "相同" if a == b else "不同"
    print(f"\n【{name}】两次输出：{same}")
    print(f"  seed=42   : {a!r}")
    print(f"  seed=2024 : {b!r}")

# --- temperature=0.0 单独验证：do_sample=True 会报错，等价做法是 do_sample=False ---
print("\n【temperature=0.0 + do_sample=True】")
try:
    print("  ", run(42, do_sample=True, temperature=0.0, top_p=0.95))
except ValueError as e:
    print(f"  报错 -> {e}")
print("  -> 正确表达「贪心」应直接 do_sample=False，temperature 不再起作用。")