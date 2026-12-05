from pathlib import Path
import sys

# 将项目根目录 (D:\project\Myminimind) 自动追加到 Python 模块查找路径中
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from transformers import AutoTokenizer

# 加载 minimind-3 官方 tokenizer（词表 6400，Byte-Level BPE）
TOKENIZER_DIR = ROOT / "minimind-3"
tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))


def show(text: str):
    """编码一段文字，打印 ids 和切分边界。"""
    ids = tok.encode(text)
    parts = [tok.decode([i]) for i in ids]  # 每个 id 单独解码，看切分边界
    print(f"text : {text}")
    print(f"  ids : {ids}")
    print(f"  cut : {' | '.join(parts)}")
    print()


# ============================================================
# 练习 1：同一个句子，词序不同（'猫追狗' vs '狗追猫'）
# 观察点：tokenizer 是否不同？id 是否不同？
# 预期结论：BPE 按「字节序列 + 高频合并规则」切分，
#           词序一变，字节序列就变，所以切出的 token 和 id 都会不同。
# ============================================================
print("=" * 20 + " 练习 1：'猫追狗' vs '狗追猫' " + "=" * 20)
show("猫追狗")
show("狗追猫")

# 再进一步：拆出每个「字」单独编码作对照
print("---- 单个字对照（观察每个字的独立 id，以及组合时是否合并）----")
for ch in ["猫", "追", "狗"]:
    show(ch)


# ============================================================
# 练习 2：「苹果」「公司」「苹果公司」哪个是独立 token？
# 观察点：BPE 是否把高频的「苹果」「公司」合并成单 token，
#         以及连在一起的「苹果公司」是复用这两个 token，还是另有合并。
# 预期结论：高频词各自成 token；组合高频到一定程度会再融合成新词 token。
# ============================================================
print("=" * 20 + " 练习 2：'苹果公司' 的切分 " + "=" * 20)
show("苹果")
show("公司")
show("苹果公司")

# 验证对照：明显不是词的「苹狗司」看是否依旧按字切
print("---- 对照：生造词（观察合并规则是否失效）----")
show("苹狗司")


# ============================================================
# 练习 3：skip_special_tokens=False vs True 对比
# 观察点：special token（如 <|im_start|> id=1、<|im_end|> id=2、
#         <|endoftext|> id=0）在解码时是否被隐藏。
# 预期结论：skip_special_tokens=True 时会把 special token 从输出里剔除；
#           False 时原样显示。
# ============================================================
print("=" * 20 + " 练习 3：special token 解码是否被隐藏 " + "=" * 20)

# 构造一条带 special token 的对话，含普通的文字 id 和 special id
some_ids = tok.encode('<|im_start|>user\n你好<|im_end|>')
print(f"some_ids : {some_ids}\n")

for skip in [False, True]:
    text = tok.decode(some_ids, skip_special_tokens=skip)
    print(f"skip_special_tokens={str(skip):5} -> {text!r}")

# 对照：单独解码每个 id，标出哪些是 special token
print("\n---- 逐个 id 对照（标出 special/普通）----")
for i in some_ids:
    is_special = i in tok.all_special_ids
    piece = tok.decode([i], skip_special_tokens=False)
    # 单独解码 special id 时，tokenizers 可能返回空，需单独处理
    if not piece:
        piece = tok.convert_ids_to_tokens(i)
    print(f"  id {i:5} | special={is_special!s:5} | decode={piece!r}")


# ============================================================
# 练习 4：apply_chat_template 展开对话
# 观察点：结构化消息 [{role, content}] 如何被 chat template
#         压平成一段带 <|im_start|>(id=1) / <|im_end|>(id=2) 的文本；
#         add_generation_prompt=True 时会在末尾追加 assistant 头，
#         好让模型接着续写回答。
# 预期结论：每个 role 用 id1 开头、id2 结尾；
#           add_generation_prompt 追加的 <|im_start|>assistant 处没有 id2。
# ============================================================
print("=" * 20 + " 练习 4：chat template 展开 " + "=" * 20)

messages = [{"role": "user", "content": "你好"}]
prompt = tok.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
print(f"prompt : {prompt!r}\n")

ids = tok.encode(prompt)
print(f"ids    : {ids}\n")

# 逐 id 标记 id=1 (<|im_start|>) 和 id=2 (<|im_end|>) 的位置
print("---- id 1 / id 2 的位置 ----")
for pos, i in enumerate(ids):
    if i == 1:
        print(f"  pos {pos:2} : id=1  <|im_start|>")
    elif i == 2:
        print(f"  pos {pos:2} : id=2  <|im_end|>")
    else:
        print(f"  pos {pos:2} : id={i}  {tok.decode([i])!r}")