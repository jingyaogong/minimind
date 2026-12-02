# MiniMind 下载完整性检查
# 用途：git clone HuggingFace/ModelScope 仓库时若未安装 git-lfs，
#       tokenizer.json 等大文件会退化为几百字节的 LFS 指针文件，
#       加载时报出难懂的 JSON/EOF 错误。本脚本在训练或推理前提前发现这类问题。
#
# 用法：
#   python scripts/download_check.py                # 检查默认目录（./model ./out 及 ./minimind*）
#   python scripts/download_check.py <目录>...      # 检查指定目录
#   python scripts/download_check.py --quiet        # 只输出问题，全部正常则静默
#
# 退出码：0 = 全部正常；1 = 发现问题（可用于 CI 或脚本前置校验）。
# 仅依赖 Python 标准库。

import json
import os
import sys

# LFS 指针文件的特征：纯文本、体积小、以该协议行开头
LFS_POINTER_PREFIX = "version https://git-lfs"

# 各目录期望存在的文件（存在目录但缺失时提示，不视为错误）
EXPECTED_FILES = {
    "transformers": ["config.json", "tokenizer_config.json"],
    "pytorch": [],  # .pth 权重按前缀匹配，见下方检查
}

# 合理的最小体积：低于该值的非指针大文件视为可疑（64M 模型的权重远大于此）
MIN_WEIGHT_BYTES = 1 * 1024 * 1024  # 1 MiB
MIN_TOKENIZER_BYTES = 10 * 1024  # 10 KiB，正常 tokenizer.json 约 450 KiB


def is_lfs_pointer(path):
    """判断文件是否为未下载完整的 git-lfs 指针文件。"""
    try:
        if os.path.getsize(path) > 1024:  # 指针文件不超过几百字节
            return False
        with open(path, "rb") as f:
            head = f.read(len(LFS_POINTER_PREFIX) + 8)
        return head.startswith(LFS_POINTER_PREFIX.encode())
    except OSError:
        return False


def is_probably_json(path):
    """尝试解析 JSON，返回 (是否有效, 错误信息)。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            json.load(f)
        return True, ""
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return False, str(e)


def check_dir(path, problems, warnings):
    """检查单个模型目录，把发现的问题追加到 problems / warnings。"""
    if not os.path.isdir(path):
        problems.append(f"[缺失] 目录不存在：{path}")
        return

    files = sorted(os.listdir(path))
    if not files:
        problems.append(f"[空目录] {path}")
        return

    has_weight = False
    for name in files:
        full = os.path.join(path, name)
        if not os.path.isfile(full):
            continue
        size = os.path.getsize(full)

        if size == 0:
            # 空的 .py 文件是正常的包标记，不算问题
            if not name.endswith(".py"):
                problems.append(f"[空文件] {full}")
            continue

        if is_lfs_pointer(full):
            problems.append(
                f"[LFS指针] {full} 只有 {size} 字节，是 git-lfs 指针而非真实文件。\n"
                f"  修复：安装 git-lfs 后在该仓库目录执行 `git lfs pull`；\n"
                f"  或改用 modelscope/huggingface 命令行下载，例如：\n"
                f"    modelscope download --model gongjy/minimind-3 --local_dir ./minimind-3"
            )
            continue

        # tokenizer.json 需为合法 JSON 且体积合理
        if name == "tokenizer.json":
            if size < MIN_TOKENIZER_BYTES:
                problems.append(f"[可疑] {full} 仅 {size} 字节，正常约 450 KiB，可能下载不完整")
            else:
                ok, err = is_probably_json(full)
                if not ok:
                    problems.append(f"[损坏] {full} 不是合法 JSON：{err}")
            continue

        if name == "config.json":
            ok, err = is_probably_json(full)
            if not ok:
                problems.append(f"[损坏] {full} 不是合法 JSON：{err}")
            continue

        # .pth 权重：体积过小视为可疑
        if name.endswith(".pth"):
            has_weight = True
            if size < MIN_WEIGHT_BYTES:
                problems.append(
                    f"[可疑] {full} 仅 {size} 字节，64M 模型权重应远大于 1 MiB，可能下载不完整"
                )
            continue

        if name.endswith((".safetensors", ".bin")):
            has_weight = True
            if size < MIN_WEIGHT_BYTES:
                problems.append(
                    f"[可疑] {full} 仅 {size} 字节，权重文件应远大于 1 MiB，可能下载不完整"
                )

    # transformers 格式目录（含 .safetensors/.bin 权重）缺关键文件时提醒；
    # 仓库自带的 model/ 是原生 torch 格式，配置由代码生成，本就没有 config.json
    if any(n.endswith((".safetensors", ".bin")) for n in files):
        for expected in EXPECTED_FILES["transformers"]:
            if expected not in files:
                warnings.append(f"[缺文件] {os.path.join(path, expected)} 不存在，transformers 加载会失败")
    if not has_weight and not any(n.endswith((".json", ".py")) for n in files):
        warnings.append(f"[无权重] {path} 中未发现 .pth/.safetensors/.bin 权重文件")


def default_dirs():
    """默认检查：仓库自带 model 目录、out 权重目录、以及常见克隆产物目录。"""
    dirs = ["model", "out"]
    for name in sorted(os.listdir(".")):
        if name.startswith("minimind") and os.path.isdir(name):
            dirs.append(name)
    return [d for d in dirs if os.path.isdir(d)]


def main():
    args = [a for a in sys.argv[1:] if a != "--quiet"]
    quiet = "--quiet" in sys.argv
    targets = args if args else default_dirs()

    problems, warnings = [], []
    for t in targets:
        check_dir(t, problems, warnings)

    if not quiet:
        for w in warnings:
            print(f"提示：{w}")
    for p in problems:
        print(f"问题：{p}")

    if problems:
        print(f"\n共 {len(problems)} 个问题，请先修复再训练/推理。")
        sys.exit(1)
    if not quiet:
        print("检查通过：未发现 LFS 指针、空文件或损坏的 JSON。")


if __name__ == "__main__":
    main()
