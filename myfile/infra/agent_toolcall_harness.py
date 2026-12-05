"""MiniMind 多轮 Agent Tool-Call 运行时与安全护栏评测脚手架。

结合了 `scripts/eval_toolcall.py`、`trainer/train_agent.py` 与 `StaticKVCache`，实现：
1. 跨轮次前缀 KV Cache 复用（基于边界标记切片仅增量 prefill `obs_delta`）
2. 工具 Schema 与参数类型校验（`validate_tool_call`）
3. 错格式分类与 O(1) KV 回滚重试（`cache.rollback_to()`）
4. 滑动窗口死循环检测（防重复相同工具调用空转）
5. 结构化 JSONL Trace 持久化（记录每轮增量 token、节省比例、状态与耗时）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from myfile.infra.cache_impl import StaticKVCache
from myfile.infra.runtime_utils import (
    compute_observation_delta_ids,
    load_minimind3_model,
    sync_device,
)
from trainer.trainer_utils import safe_math_eval, setup_seed

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_math",
            "description": "计算数学表达式的结果，支持加减乘除、幂运算、开方等",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "数学表达式，如123+456"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间，支持指定时区",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string", "default": "Asia/Shanghai"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "random_number",
            "description": "生成指定范围内的随机数",
            "parameters": {
                "type": "object",
                "properties": {"min": {"type": "integer", "default": 0}, "max": {"type": "integer", "default": 100}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unit_converter",
            "description": "进行单位换算，支持长度、重量、温度等",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "获取指定城市的当前天气信息，包括温度、湿度和天气状况",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "查询两种货币之间的实时汇率",
            "parameters": {
                "type": "object",
                "properties": {"from_currency": {"type": "string"}, "to_currency": {"type": "string"}},
                "required": ["from_currency", "to_currency"],
            },
        },
    },
]

TOOL_MAP = {t["function"]["name"]: t for t in TOOLS}

UNIT_RATES = {
    ("km", "miles"): 0.621371,
    ("miles", "km"): 1.60934,
    ("kg", "pounds"): 2.20462,
    ("pounds", "kg"): 0.453592,
}

WEATHER_TABLE = {
    "北京": ("28°C", "晴"),
    "上海": ("21°C", "多云"),
    "Tokyo": ("18°C", "晴"),
    "东京": ("18°C", "晴"),
}

EXCHANGE_TABLE = {
    ("USD", "CNY"): 7.21,
    ("EUR", "CNY"): 7.85,
    ("CNY", "USD"): 0.1387,
}


def _convert_unit(args: dict[str, Any]) -> dict[str, Any]:
    val = float(args["value"])
    f_u = str(args["from_unit"]).lower()
    t_u = str(args["to_unit"]).lower()
    if f_u == "celsius" and t_u == "fahrenheit":
        res = round(val * 1.8 + 32.0, 2)
    elif f_u == "fahrenheit" and t_u == "celsius":
        res = round((val - 32.0) / 1.8, 2)
    else:
        res = round(val * UNIT_RATES.get((f_u, t_u), 1.0), 4)
    return {"result": res, "from": f"{val} {args['from_unit']}", "to": args["to_unit"]}


TOOL_IMPL = {
    "calculate_math": lambda a: {"result": str(safe_math_eval(str(a["expression"])))},
    "get_current_time": lambda a: {
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": a.get("timezone", "Asia/Shanghai"),
    },
    "random_number": lambda a: {"result": random.randint(int(a.get("min", 0)), int(a.get("max", 100)))},
    "unit_converter": _convert_unit,
    "get_current_weather": lambda a: (
        lambda w: {"city": a["location"], "temperature": w[0], "humidity": "60%", "condition": w[1]}
    )(WEATHER_TABLE.get(a["location"], ("22°C", "晴"))),
    "get_exchange_rate": lambda a: {
        "from": a["from_currency"],
        "to": a["to_currency"],
        "rate": EXCHANGE_TABLE.get((a["from_currency"].upper(), a["to_currency"].upper()), 7.15),
    },
}


def parse_and_validate_tool_calls(
    text: str, allowed_tools: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """解析 `<tool_call>` 并执行结构化 Schema 校验。

    返回 `(parsed_calls, error_class, error_detail)`。
    """
    if "<tool_call>" in text and "</tool_call>" not in text:
        return [], "UNCLOSED_TAG", "存在未闭合的 <tool_call> 标签"

    raw_blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if not raw_blocks:
        return [], None, None

    allowed_map = {t["function"]["name"]: t["function"]["parameters"] for t in allowed_tools}
    parsed: list[dict[str, Any]] = []
    for block in raw_blocks:
        try:
            obj = json.loads(block.strip())
        except json.JSONDecodeError as exc:
            return [], "MALFORMED_JSON", f"工具调用 JSON 解析失败: {exc}"

        if not isinstance(obj, dict) or "name" not in obj:
            return [], "SCHEMA_VALIDATION_ERROR", "工具调用对象缺少 name 字段"

        name = obj["name"]
        if name not in allowed_map:
            return [], "UNKNOWN_TOOL", f"未授权或不存在的工具: {name}"

        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError as exc:
                return [], "MALFORMED_JSON", f"arguments 字符串 JSON 解析失败: {exc}"
        if not isinstance(args, dict):
            return [], "SCHEMA_VALIDATION_ERROR", f"工具 {name} 的 arguments 必须为 JSON object"

        schema = allowed_map[name]
        for req_key in schema.get("required", []):
            if req_key not in args or args[req_key] in (None, ""):
                return [], "SCHEMA_VALIDATION_ERROR", f"工具 {name} 缺少必填参数: {req_key}"

        props = schema.get("properties", {})
        for k, val in args.items():
            if k in props:
                expected_type = props[k].get("type")
                if expected_type == "string" and not isinstance(val, str):
                    return [], "SCHEMA_VALIDATION_ERROR", f"参数 {k} 期望 string，实际 {type(val).__name__}"
                if expected_type == "number" and not isinstance(val, (int, float)):
                    return [], "SCHEMA_VALIDATION_ERROR", f"参数 {k} 期望 number，实际 {type(val).__name__}"
                if expected_type == "integer" and not isinstance(val, int):
                    return [], "SCHEMA_VALIDATION_ERROR", f"参数 {k} 期望 integer，实际 {type(val).__name__}"

        parsed.append({"name": name, "arguments": args})
    return parsed, None, None


class DeadLoopDetector:
    """滑动窗口检测连续/重复相同工具调用，防止 Agent 空转消耗预算。"""

    def __init__(self, max_repeat: int = 2) -> None:
        self.max_repeat = max_repeat
        self.history: list[str] = []

    def check_and_record(self, calls: list[dict[str, Any]]) -> str | None:
        sig_payload = json.dumps(calls, sort_keys=True, ensure_ascii=False)
        sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:12]
        self.history.append(sig)
        if len(self.history) >= self.max_repeat and len(set(self.history[-self.max_repeat :])) == 1:
            return f"连续 {self.max_repeat} 轮调用完全相同的工具签名 ({sig})"
        return None


@torch.inference_mode()
def generate_step_with_static_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    chunk_ids: list[int],
    cache: StaticKVCache,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    do_sample: bool = False,
) -> tuple[str, list[int]]:
    """向 StaticKVCache 增量喂入 `chunk_ids` 并逐 token 解码，返回生成文本及不含 EOS 的 token IDs。"""
    device = cache.device
    inp = torch.tensor([chunk_ids], dtype=torch.long, device=device)
    out = model(inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
    logits = out.logits[:, -1, :]

    gen_ids: list[int] = []
    eos_id = tokenizer.eos_token_id
    for _ in range(max_new_tokens):
        if do_sample and temperature > 0:
            probs = torch.softmax(logits.float() / temperature, dim=-1)
            next_tok = int(torch.multinomial(probs, num_samples=1).item())
        else:
            next_tok = int(torch.argmax(logits, dim=-1).item())

        if next_tok == eos_id:
            break
        gen_ids.append(next_tok)
        if len(gen_ids) >= max_new_tokens:
            break

        next_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        out = model(next_tensor, past_key_values=cache, use_cache=True, logits_to_keep=1)
        logits = out.logits[:, -1, :]

    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text, gen_ids


@torch.inference_mode()
def run_agent_session(
    case_id: str,
    prompt: str,
    allowed_tool_names: list[str],
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    max_turns: int = 4,
    max_retries: int = 1,
    capacity: int = 1024,
    fault_injection: str | None = None,
    trace_file: Path | None = None,
) -> dict[str, Any]:
    tools = [TOOL_MAP[n] for n in allowed_tool_names]
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    dtype = next(model.parameters()).dtype
    cache = StaticKVCache.from_model(model, batch_size=1, capacity=capacity, dtype=dtype, device=next(model.parameters()).device)
    loop_detector = DeadLoopDetector(max_repeat=2)

    init_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, tools=tools, open_thinking=False
    )
    chunk_ids = tokenizer(init_text, add_special_tokens=False)["input_ids"]
    initial_prompt_tokens = len(chunk_ids)

    total_actual_prefill_tokens = 0
    total_naive_prefill_tokens = 0
    rollback_count = 0
    final_status = "COMPLETED"
    final_answer = ""
    turn_logs: list[dict[str, Any]] = []

    fault_triggered = False

    for turn in range(1, max_turns + 1):
        sync_device(cache.device)
        t_start = time.perf_counter()
        naive_full_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, tools=tools, open_thinking=False
        )
        naive_full_tokens = len(tokenizer(naive_full_str, add_special_tokens=False)["input_ids"])
        total_naive_prefill_tokens += naive_full_tokens
        total_actual_prefill_tokens += len(chunk_ids)

        pre_gen_offset = cache.valid_length
        # 若为首轮注入故障，则通过写入畸形 token 序列模拟生成失败与回滚
        if fault_injection == "malformed_json" and not fault_triggered and turn == 1:
            fault_triggered = True
            # 先把首轮 prompt 写入缓存
            model(torch.tensor([chunk_ids], dtype=torch.long, device=cache.device), past_key_values=cache, use_cache=True, logits_to_keep=1)
            pre_bad_offset = cache.valid_length
            bad_str = '<tool_call>\n{"name": "calculate_math", "arguments": {bad_json\n</tool_call>'
            bad_ids = tokenizer(bad_str, add_special_tokens=False)["input_ids"]
            model(torch.tensor([bad_ids], dtype=torch.long, device=cache.device), past_key_values=cache, use_cache=True, logits_to_keep=1)
            raw_text, gen_ids = bad_str, bad_ids
            calls, err_cls, err_detail = parse_and_validate_tool_calls(raw_text, tools)
            # 触发 O(1) 回滚并重采样正确输出
            assert err_cls == "MALFORMED_JSON"
            cache.rollback_to(pre_bad_offset)
            rollback_count += 1
            # 从空 chunk (使用最后 cached token? 回滚到 prompt 末尾后重新用最后一个 token 触发 logits，或直接回滚到 pre_bad_offset - 1)
            # 为展示零重复全量重算，这里回滚到 pre_bad_offset - 1，仅重算 1 个边界 token 即可接续生成
            last_prompt_tok = chunk_ids[-1:]
            cache.rollback_to(pre_bad_offset - 1)
            raw_text, gen_ids = generate_step_with_static_cache(
                model, tokenizer, last_prompt_tok, cache, max_new_tokens=96, do_sample=False
            )
            calls, err_cls, err_detail = parse_and_validate_tool_calls(raw_text, tools)
        elif fault_injection == "dead_loop" and turn <= 2:
            if turn == 1:
                raw_text, gen_ids = generate_step_with_static_cache(
                    model, tokenizer, chunk_ids, cache, max_new_tokens=96, do_sample=False
                )
            else:
                # 第 2 轮强制复现相同工具调用以测试滑动窗口熔断
                model(torch.tensor([chunk_ids], dtype=torch.long, device=cache.device), past_key_values=cache, use_cache=True, logits_to_keep=1)
                raw_text = messages[-2]["content"]
                gen_ids = tokenizer(raw_text, add_special_tokens=False)["input_ids"]
            calls, err_cls, err_detail = parse_and_validate_tool_calls(raw_text, tools)
        else:
            raw_text, gen_ids = generate_step_with_static_cache(
                model, tokenizer, chunk_ids, cache, max_new_tokens=128, do_sample=False
            )
            calls, err_cls, err_detail = parse_and_validate_tool_calls(raw_text, tools)
            retries_left = max_retries
            while err_cls is not None and retries_left > 0:
                retries_left -= 1
                rollback_count += 1
                # 回滚至本次 prompt 最后一个 token 前，仅重跑 1 个 token，避免全历史重算
                rewind_pos = max(pre_gen_offset, cache.valid_length - len(gen_ids) - 1)
                cache.rollback_to(rewind_pos)
                seed_tok = chunk_ids[-1:]
                raw_text, gen_ids = generate_step_with_static_cache(
                    model, tokenizer, seed_tok, cache, max_new_tokens=128, temperature=0.4, do_sample=True
                )
                calls, err_cls, err_detail = parse_and_validate_tool_calls(raw_text, tools)

        sync_device(cache.device)
        turn_ms = (time.perf_counter() - t_start) * 1000.0

        loop_reason = loop_detector.check_and_record(calls) if calls else None
        if loop_reason:
            final_status = "DEAD_LOOP_ABORTED"
            record = {
                "case_id": case_id,
                "turn": turn,
                "incremental_prefill_tokens": len(chunk_ids),
                "naive_full_prefill_tokens": naive_full_tokens,
                "saved_prefill_tokens": naive_full_tokens - len(chunk_ids),
                "kv_valid_length": cache.valid_length,
                "tool_calls": calls,
                "error_class": "DEAD_LOOP_DETECTED",
                "error_detail": loop_reason,
                "rollback_count": rollback_count,
                "latency_ms": round(turn_ms, 3),
                "status": final_status,
            }
            turn_logs.append(record)
            break

        if err_cls is not None:
            # 重试耗尽仍失败时，将结构化错误信息回填到 Observation 供下一轮自愈
            a_msg = {"role": "assistant", "content": raw_text}
            messages.append(a_msg)
            messages.append({"role": "tool", "content": json.dumps({"error": err_cls, "detail": err_detail}, ensure_ascii=False)})
            chunk_ids = compute_observation_delta_ids(
                tokenizer, messages, a_msg, tools=tools, open_thinking=False, last_gen_ended_with_eos=False
            )
            turn_logs.append(
                {
                    "case_id": case_id,
                    "turn": turn,
                    "incremental_prefill_tokens": len(chunk_ids),
                    "naive_full_prefill_tokens": naive_full_tokens,
                    "saved_prefill_tokens": naive_full_tokens - len(chunk_ids),
                    "kv_valid_length": cache.valid_length,
                    "tool_calls": [],
                    "error_class": err_cls,
                    "rollback_count": rollback_count,
                    "latency_ms": round(turn_ms, 3),
                    "status": "ERROR_FEEDBACK_INJECTED",
                }
            )
            continue

        if not calls:
            final_answer = raw_text.strip()
            turn_logs.append(
                {
                    "case_id": case_id,
                    "turn": turn,
                    "incremental_prefill_tokens": len(chunk_ids),
                    "naive_full_prefill_tokens": naive_full_tokens,
                    "saved_prefill_tokens": naive_full_tokens - len(chunk_ids),
                    "kv_valid_length": cache.valid_length,
                    "tool_calls": [],
                    "error_class": None,
                    "rollback_count": rollback_count,
                    "latency_ms": round(turn_ms, 3),
                    "status": "FINAL_ANSWER",
                }
            )
            break

        a_msg = {"role": "assistant", "content": raw_text}
        messages.append(a_msg)
        for c in calls:
            fn = TOOL_IMPL[c["name"]]
            try:
                res = fn(c["arguments"])
            except Exception as exc:
                res = {"error": str(exc)}
            messages.append({"role": "tool", "content": json.dumps(res, ensure_ascii=False)})

        next_chunk_ids = compute_observation_delta_ids(
            tokenizer, messages, a_msg, tools=tools, open_thinking=False, last_gen_ended_with_eos=False
        )
        turn_logs.append(
            {
                "case_id": case_id,
                "turn": turn,
                "incremental_prefill_tokens": len(chunk_ids),
                "naive_full_prefill_tokens": naive_full_tokens,
                "saved_prefill_tokens": naive_full_tokens - len(chunk_ids),
                "kv_valid_length": cache.valid_length,
                "tool_calls": calls,
                "error_class": None,
                "rollback_count": rollback_count,
                "latency_ms": round(turn_ms, 3),
                "status": "TOOL_EXECUTED",
            }
        )
        chunk_ids = next_chunk_ids
    else:
        final_status = "MAX_TURNS_REACHED"

    if trace_file is not None:
        with trace_file.open("a", encoding="utf-8") as f:
            for rec in turn_logs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    saved_pct = (
        round((1.0 - total_actual_prefill_tokens / total_naive_prefill_tokens) * 100.0, 2)
        if total_naive_prefill_tokens > 0
        else 0.0
    )
    return {
        "case_id": case_id,
        "prompt": prompt,
        "status": final_status,
        "turns": len(turn_logs),
        "initial_prompt_tokens": initial_prompt_tokens,
        "actual_prefill_tokens": total_actual_prefill_tokens,
        "naive_prefill_tokens": total_naive_prefill_tokens,
        "prefill_saved_pct": saved_pct,
        "rollback_count": rollback_count,
        "final_answer": final_answer,
        "turn_logs": turn_logs,
    }


AUTO_EVAL_CASES = [
    {
        "case_id": "case_1_math",
        "prompt": "帮我算一下 256 乘以 37 等于多少",
        "tools": ["calculate_math", "get_current_time"],
        "fault_injection": None,
    },
    {
        "case_id": "case_2_unit_convert",
        "prompt": "帮我把100公里换算成英里",
        "tools": ["unit_converter", "calculate_math"],
        "fault_injection": None,
    },
    {
        "case_id": "case_3_weather",
        "prompt": "北京今天天气怎么样？",
        "tools": ["get_current_weather", "get_current_time"],
        "fault_injection": None,
    },
    {
        "case_id": "case_4_fx_rate",
        "prompt": "查一下美元兑人民币汇率",
        "tools": ["get_exchange_rate", "get_current_time"],
        "fault_injection": None,
    },
    {
        "case_id": "case_5_malformed_json_rollback",
        "prompt": "请计算 128 乘以 16 等于多少",
        "tools": ["calculate_math", "unit_converter"],
        "fault_injection": "malformed_json",
    },
    {
        "case_id": "case_6_dead_loop_guard",
        "prompt": "北京今天天气怎么样？",
        "tools": ["get_current_weather", "get_current_time"],
        "fault_injection": "dead_loop",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniMind StaticKVCache Agent Tool-Call Harness")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", default=None, choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--auto-eval", action="store_true", help="运行 6 组自动化评测与故障恢复测试")
    parser.add_argument(
        "--trace-out",
        default=str(REPO_ROOT / "Mydocs" / "records" / "agent_harness_traces.jsonl"),
        help="JSONL trace 输出路径",
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但当前环境不可用 CUDA")

    setup_seed(42)
    chosen_dtype = args.dtype or ("float16" if args.device == "cuda" else "float32")
    dtype_map = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}

    model, tokenizer = load_minimind3_model(device=args.device, dtype=dtype_map[chosen_dtype], patch_static_cache=True)
    trace_path = Path(args.trace_out)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    if trace_path.exists():
        trace_path.unlink()

    if args.auto_eval:
        summaries = []
        for c in AUTO_EVAL_CASES:
            res = run_agent_session(
                c["case_id"],
                c["prompt"],
                c["tools"],
                model,
                tokenizer,
                fault_injection=c["fault_injection"],
                trace_file=trace_path,
            )
            summaries.append(res)
            print(
                f"[{res['case_id']}] status={res['status']} turns={res['turns']} "
                f"prefill={res['actual_prefill_tokens']}/{res['naive_prefill_tokens']} "
                f"(节省 {res['prefill_saved_pct']}%) rollbacks={res['rollback_count']}"
            )
            if res["final_answer"]:
                print(f"  -> answer: {res['final_answer']}")
        print(f"\nTrace 已写入: {trace_path}")
    else:
        print("请指定 --auto-eval 运行非交互评测套件，或修改脚本传入自定义 prompt。")


if __name__ == "__main__":
    main()
