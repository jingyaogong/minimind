"""Read tool calls from a generated answer and validate their arguments for the demos."""

import json
import re


def parse_tool_calls(text, open_thinking=False):
    if open_thinking:
        text = "<think>" + text
    calls = []
    blocks = r"<think>.*?(?:</think>|$)|</think>|<tool_call>(.*?)</tool_call>"
    for match in re.finditer(blocks, text, flags=re.DOTALL):
        if match.group(0) == "</think>":
            # The chat template can supply the opening thought tag before generation.
            calls.clear()
            continue
        payload = match.group(1)
        if payload is None:
            continue
        try:
            call = json.loads(payload)
        except (ValueError, RecursionError):
            continue
        if isinstance(call, dict) and isinstance(call.get("name"), str) and call["name"].strip():
            calls.append({"name": call["name"], "arguments": call.get("arguments", {})})
    return calls


def tool_arguments(name, raw, schemas, valid_names=None):
    if not isinstance(name, str) or name not in schemas:
        raise ValueError(f"未知工具: {name}")
    if valid_names is not None and name not in valid_names:
        raise ValueError(f"当前样本未提供工具: {name}")
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, RecursionError) as error:
        raise ValueError(f"工具参数不是有效的 JSON 对象: {name}") from error
    if not isinstance(args, dict):
        raise ValueError(f"工具参数必须是 JSON 对象: {name}")
    required = schemas[name]["function"]["parameters"].get("required", [])
    missing = [key for key in required if args.get(key) is None]
    if missing:
        raise ValueError(f"工具 {name} 缺少参数: {', '.join(missing)}")
    return args
