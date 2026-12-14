"""把 agent_rl_math.jsonl 中可逐项校验的算式转换为并行工具调用示范。"""
import argparse
import json
import os
import re
import sys
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trainer.trainer_utils import safe_math_eval


def convert(sample, as_list=False):
    messages = sample.get("conversations", [])
    if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
        return
    if any(messages[-1].get(k) for k in ("content", "reasoning_content", "tool_calls")):
        return
    tools = json.loads(messages[0].get("tools") or "[]")
    if not any(t.get("function", {}).get("name") == "calculate_math" for t in tools):
        return

    # 按题面顺序核对所有算式，避免将一部分调用当成完整示范。
    spans = re.findall(r"(?:[0-9()（）+*/%^×÷− \t-]|(?<=\d)\.(?=\d))+", messages[1]["content"])
    expressions = [e.strip() for e in spans if re.search(r"[+*/%^×÷−-]", e)]
    targets = sample.get("gt")
    if not expressions or not isinstance(targets, list) or len(expressions) != len(targets):
        return
    results = [safe_math_eval(e) for e in expressions]
    if any(Decimal(str(r)) != Decimal(str(g)) for r, g in zip(results, targets)):
        return

    question = messages[1]
    if as_list and len(expressions) > 1:
        question = {**question, "content": ", ".join(expressions)}
    calls = [{"name": "calculate_math", "arguments": {"expression": e}} for e in expressions]
    answer = "\n".join(f"{e} = {r}" for e, r in zip(expressions, results))
    return {"conversations": [
        messages[0], question,
        {"role": "assistant", "content": "", "tool_calls": json.dumps(calls, ensure_ascii=False)},
        *[{"role": "tool", "content": json.dumps({"result": str(r)})} for r in results],
        {"role": "assistant", "content": answer},
    ]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="agent_rl_math.jsonl 路径")
    parser.add_argument("output", help="新建的 SFT JSONL 路径")
    parser.add_argument("--as-list", action="store_true", help="将多项题改写为逗号分隔的算式列表")
    args = parser.parse_args()
    with open(args.source, encoding="utf-8") as src, open(args.output, "x", encoding="utf-8") as dst:
        written = skipped = 0
        for line in src:
            try:
                example = convert(json.loads(line), args.as_list)
            except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError):
                example = None
            if example:
                dst.write(json.dumps(example, ensure_ascii=False) + "\n")
                written += 1
            else:
                skipped += 1
        print(f"写入 {written} 条，跳过 {skipped} 条")
