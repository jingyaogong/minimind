"""Separate visible assistant output from reasoning before reading tool calls."""

import json
import re


def visible_parts(text, open_thinking=False):
    parts, start = [], 0
    thinking = open_thinking
    for match in re.finditer(r"<tool_call>.*?</tool_call>|</?think>", text, flags=re.DOTALL):
        tag = match.group()
        if tag.startswith("<tool_call>"):
            # Delimiters inside tool argument strings belong to the payload.
            continue
        if tag == "<think>" and not thinking:
            parts.append(text[start:match.start()])
        elif tag == "</think>" and not thinking:
            # Text-only callers may omit a thought prefix supplied by the template.
            parts.clear()
        thinking = tag == "<think>"
        start = match.end()
    if not thinking:
        parts.append(text[start:])
    return parts


def visible_answer(text, open_thinking=False):
    return "\n".join(visible_parts(text, open_thinking)).strip()


def tool_call_objects(text, open_thinking=False):
    for part in visible_parts(text, open_thinking):
        for payload in re.findall(r"<tool_call>(.*?)</tool_call>", part, flags=re.DOTALL):
            try:
                call = json.loads(payload)
            except (ValueError, RecursionError):
                continue
            if isinstance(call, dict):
                yield call


def parse_tool_calls(text, open_thinking=False):
    return [{"name": call["name"], "arguments": call.get("arguments", {})}
            for call in tool_call_objects(text, open_thinking)
            if isinstance(call.get("name"), str) and call["name"].strip()]


def decode_arguments(name, raw):
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, RecursionError) as error:
        raise ValueError(f"工具参数不是有效的 JSON 对象: {name}") from error
    if not isinstance(args, dict):
        raise ValueError(f"工具参数必须是 JSON 对象: {name}")
    return args


def tool_arguments(name, raw, schemas, valid_names=None):
    if not isinstance(name, str) or name not in schemas:
        raise ValueError(f"未知工具: {name}")
    if valid_names is not None and name not in valid_names:
        raise ValueError(f"当前样本未提供工具: {name}")
    args = decode_arguments(name, raw)
    required = schemas[name]["function"]["parameters"].get("required", [])
    missing = [key for key in required if args.get(key) is None]
    if missing:
        raise ValueError(f"工具 {name} 缺少参数: {', '.join(missing)}")
    return args
