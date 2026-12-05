"""MiniMind StaticKVCache 性能基准测试：
1. 单轮推理对照（动态 torch.cat vs 预分配 StaticKVCache）
2. 多轮 Agent Tool-Call 前缀 KV 复用 + O(1) 回滚对照（全量重算 vs 增量 StaticKVCache 复用）
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from myfile.infra.cache_impl import StaticKVCache, enable_static_kv_cache
from myfile.infra.runtime_utils import (
    compute_observation_delta_ids,
    load_minimind3_model,
    sync_device,
)

WORKLOAD_SPECS = [
    {"name": "p128_n64_b1", "batch": 1, "prompt_len": 128, "decode_steps": 64},
    {"name": "p256_n128_b1", "batch": 1, "prompt_len": 256, "decode_steps": 128},
    {"name": "p512_n128_b1", "batch": 1, "prompt_len": 512, "decode_steps": 128},
    {"name": "p128_n64_b4", "batch": 4, "prompt_len": 128, "decode_steps": 64},
]


def _measure_single_run(
    model: MiniMindForCausalLM,
    prompt_ids: torch.Tensor,
    decode_ids: torch.Tensor,
    mode: str,
    device: str,
) -> dict[str, Any]:
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    batch, prompt_len = prompt_ids.shape
    decode_steps = decode_ids.shape[1]
    total_len = prompt_len + decode_steps
    dtype = next(model.parameters()).dtype

    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        baseline_allocated = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    static_cache = (
        StaticKVCache.from_model(model, batch_size=batch, capacity=total_len, dtype=dtype, device=dev)
        if mode == "static"
        else None
    )

    sync_device(dev)
    t0 = time.perf_counter()
    out = model(prompt_ids, past_key_values=static_cache, use_cache=True, logits_to_keep=1)
    sync_device(dev)
    t1 = time.perf_counter()
    past = out.past_key_values

    t2 = time.perf_counter()
    for step in range(decode_steps - 1):
        out = model(
            decode_ids[:, step : step + 1],
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        past = out.past_key_values
    sync_device(dev)
    t3 = time.perf_counter()

    prefill_ms = (t1 - t0) * 1000.0
    decode_loop_ms = (t3 - t2) * 1000.0
    post_mean_ms = decode_loop_ms / max(decode_steps - 1, 1)
    total_ms = prefill_ms + decode_loop_ms

    if mode == "static":
        valid_kv_bytes = static_cache.valid_bytes()
        allocated_kv_bytes = static_cache.allocated_bytes()
    else:
        valid_kv_bytes = sum(t.numel() * t.element_size() for pair in past for t in pair)
        allocated_kv_bytes = valid_kv_bytes

    peak_alloc = torch.cuda.max_memory_allocated(dev) if is_cuda else 0
    reserved = torch.cuda.memory_reserved(dev) if is_cuda else 0
    delta_peak = max(0, peak_alloc - baseline_allocated) if is_cuda else 0

    return {
        "prefill_forward_ms": prefill_ms,
        "post_prefill_forward_mean_ms": post_mean_ms,
        "decode_loop_ms": decode_loop_ms,
        "total_forward_ms": total_ms,
        "decode_tokens": batch * max(decode_steps - 1, 0),
        "total_tokens": batch * (prompt_len + decode_steps - 1),
        "decode_throughput_tok_s": (batch * max(decode_steps - 1, 0)) / (decode_loop_ms / 1000.0)
        if decode_loop_ms > 0
        else 0.0,
        "valid_kv_bytes": valid_kv_bytes,
        "allocated_kv_bytes": allocated_kv_bytes,
        "cuda_peak_allocated_bytes": peak_alloc,
        "cuda_delta_peak_allocated_bytes": delta_peak,
        "cuda_reserved_bytes": reserved,
    }


@torch.inference_mode()
def run_single_turn_benchmarks(
    device: str,
    dtype: torch.dtype,
    warmup: int,
    repeats: int,
    records_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    torch.manual_seed(42)
    cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=4, dropout=0.0)
    model = MiniMindForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    enable_static_kv_cache(model)

    workload_inputs = {}
    workload_meta = []
    for spec in WORKLOAD_SPECS:
        name = spec["name"]
        b, p, n = spec["batch"], spec["prompt_len"], spec["decode_steps"]
        prompt_ids = torch.randint(0, cfg.vocab_size, (b, p), device=device)
        decode_ids = torch.randint(0, cfg.vocab_size, (b, max(n - 1, 1)), device=device)
        workload_inputs[name] = (prompt_ids, decode_ids)
        workload_meta.append(
            {
                **spec,
                "prompt_sample_head": prompt_ids[0, :8].tolist(),
                "decode_sample_head": decode_ids[0, :8].tolist(),
            }
        )

    (records_dir / "workload.json").write_text(
        json.dumps(
            {
                "model_config": {
                    "hidden_size": cfg.hidden_size,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "num_attention_heads": cfg.num_attention_heads,
                    "num_key_value_heads": cfg.num_key_value_heads,
                    "head_dim": cfg.head_dim,
                    "vocab_size": cfg.vocab_size,
                },
                "dtype": str(dtype).replace("torch.", ""),
                "warmup": warmup,
                "repeats": repeats,
                "workloads": workload_meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    baseline_results = []
    static_results = []

    for spec in WORKLOAD_SPECS:
        name = spec["name"]
        prompt_ids, decode_ids = workload_inputs[name]
        for _ in range(warmup):
            _measure_single_run(model, prompt_ids, decode_ids, "dynamic", device)
            _measure_single_run(model, prompt_ids, decode_ids, "static", device)

        dyn_runs = []
        sta_runs = []
        for rep in range(repeats):
            if rep % 2 == 0:
                dyn_runs.append(_measure_single_run(model, prompt_ids, decode_ids, "dynamic", device))
                sta_runs.append(_measure_single_run(model, prompt_ids, decode_ids, "static", device))
            else:
                sta_runs.append(_measure_single_run(model, prompt_ids, decode_ids, "static", device))
                dyn_runs.append(_measure_single_run(model, prompt_ids, decode_ids, "dynamic", device))

        def summarize(runs: list[dict[str, Any]], mode_name: str) -> dict[str, Any]:
            return {
                "workload": name,
                **spec,
                "mode": mode_name,
                "prefill_forward_ms_median": statistics.median(r["prefill_forward_ms"] for r in runs),
                "post_prefill_forward_mean_ms_median": statistics.median(r["post_prefill_forward_mean_ms"] for r in runs),
                "total_forward_ms_median": statistics.median(r["total_forward_ms"] for r in runs),
                "decode_throughput_tok_s_median": statistics.median(r["decode_throughput_tok_s"] for r in runs),
                "valid_kv_bytes": runs[0]["valid_kv_bytes"],
                "allocated_kv_bytes": runs[0]["allocated_kv_bytes"],
                "cuda_peak_allocated_bytes_median": int(statistics.median(r["cuda_peak_allocated_bytes"] for r in runs)),
                "cuda_delta_peak_allocated_bytes_median": int(
                    statistics.median(r["cuda_delta_peak_allocated_bytes"] for r in runs)
                ),
                "cuda_reserved_bytes_median": int(statistics.median(r["cuda_reserved_bytes"] for r in runs)),
                "raw_runs": runs,
            }

        baseline_results.append(summarize(dyn_runs, "dynamic_torch_cat"))
        static_results.append(summarize(sta_runs, "static_preallocated_kv"))

    common_meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "dtype": str(dtype).replace("torch.", ""),
        "warmup": warmup,
        "repeats": repeats,
    }
    baseline_doc = {**common_meta, "results": baseline_results}
    static_doc = {**common_meta, "results": static_results}
    (records_dir / "baseline_dynamic_cache.json").write_text(
        json.dumps(baseline_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (records_dir / "modified_static_cache.json").write_text(
        json.dumps(static_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return baseline_doc, static_doc


@torch.inference_mode()
def run_agent_multiturn_benchmark(
    device: str,
    dtype: torch.dtype,
    warmup: int,
    repeats: int,
    records_dir: Path,
) -> dict[str, Any]:
    """基于真实 minimind-3 权重与 6 工具 Schema，对比多轮 Agent Tool-Call 全量重算 vs StaticKVCache 增量复用 + O(1) 回滚。"""
    model, tokenizer = load_minimind3_model(device=device, dtype=dtype, patch_static_cache=True)

    tools = [
        {"type": "function", "function": {"name": "calculate_math", "description": "计算数学表达式", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
        {"type": "function", "function": {"name": "unit_converter", "description": "单位换算", "parameters": {"type": "object", "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}}, "required": ["value", "from_unit", "to_unit"]}}},
        {"type": "function", "function": {"name": "get_current_weather", "description": "获取天气", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}},
        {"type": "function", "function": {"name": "get_current_time", "description": "获取时间", "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": []}}},
        {"type": "function", "function": {"name": "get_exchange_rate", "description": "查询汇率", "parameters": {"type": "object", "properties": {"from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, "required": ["from_currency", "to_currency"]}}},
        {"type": "function", "function": {"name": "translate_text", "description": "翻译文本", "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "target_language": {"type": "string"}}, "required": ["text", "target_language"]}}},
    ]

    # 构建确定性的 3 轮 Tool-Call 轨迹 + 1 次错格式重试轨迹（使用真实 tokenizer 编码）
    messages = [{"role": "user", "content": "请先查询北京现在的天气和上海现在的气温，再把28摄氏度换算成华氏度，最后汇总给我。"}]
    t1_prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, tools=tools, open_thinking=False)
    t1_prompt_ids = tokenizer(t1_prompt_str, add_special_tokens=False)["input_ids"]

    bad_t1_text = '<tool_call>\n{"name": "get_current_weather", "arguments": {location: "北京"\n</tool_call>'
    bad_t1_ids = tokenizer(bad_t1_text, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]

    t1_call_text = '<tool_call>\n{"name": "get_current_weather", "arguments": {"location": "北京"}}\n</tool_call>'
    t1_call_ids = tokenizer(t1_call_text, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    a1 = {"role": "assistant", "content": t1_call_text}
    messages.extend([a1, {"role": "tool", "content": '{"city": "北京", "temperature": "28°C", "condition": "晴"}'}])
    t2_obs_ids = compute_observation_delta_ids(
        tokenizer, messages, a1, tools=tools, open_thinking=False, last_gen_ended_with_eos=True
    )

    t2_call_text = '<tool_call>\n{"name": "unit_converter", "arguments": {"value": 28, "from_unit": "celsius", "to_unit": "fahrenheit"}}\n</tool_call>'
    t2_call_ids = tokenizer(t2_call_text, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    a2 = {"role": "assistant", "content": t2_call_text}
    messages.extend([a2, {"role": "tool", "content": '{"result": 82.4, "from": "28 celsius", "to": "fahrenheit"}'}])
    t3_obs_ids = compute_observation_delta_ids(
        tokenizer, messages, a2, tools=tools, open_thinking=False, last_gen_ended_with_eos=True
    )

    t3_ans_text = "北京当前晴，气温 28°C，换算为华氏度是 82.4°F。"
    t3_ans_ids = tokenizer(t3_ans_text, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]

    dev = torch.device(device)
    t_p1 = torch.tensor([t1_prompt_ids], device=dev)
    t_bad1 = torch.tensor([bad_t1_ids], device=dev)
    t_c1 = torch.tensor([t1_call_ids], device=dev)
    t_obs2 = torch.tensor([t2_obs_ids], device=dev)
    t_c2 = torch.tensor([t2_call_ids], device=dev)
    t_obs3 = torch.tensor([t3_obs_ids], device=dev)
    t_ans3 = torch.tensor([t3_ans_ids], device=dev)

    t2_full_prompt = torch.cat([t_p1, t_c1, t_obs2], dim=1)
    t3_full_prompt = torch.cat([t2_full_prompt, t_c2, t_obs3], dim=1)
    total_seq_len = int(t3_full_prompt.shape[1] + t_ans3.shape[1])

    def decode_tokens(tok_tensor: torch.Tensor, past: Any) -> Any:
        for i in range(tok_tensor.shape[1]):
            out = model(tok_tensor[:, i : i + 1], past_key_values=past, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
        return past, out.logits

    def run_baseline_reprefill() -> tuple[dict[str, float], torch.Tensor]:
        sync_device(dev)
        s0 = time.perf_counter()
        # Turn 1 prompt + malformed generation
        out = model(t_p1, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        past, _ = decode_tokens(t_bad1, past)
        sync_device(dev)
        s1 = time.perf_counter()

        # Retry: 无静态回滚能力时需重新 prefill t_p1，再 decode t_c1
        out = model(t_p1, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        past, _ = decode_tokens(t_c1, past)
        sync_device(dev)
        s2 = time.perf_counter()

        # Turn 2: 重新 prefill 全量历史 t2_full_prompt
        out = model(t2_full_prompt, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        past, _ = decode_tokens(t_c2, past)
        sync_device(dev)
        s3 = time.perf_counter()

        # Turn 3: 重新 prefill 全量历史 t3_full_prompt
        out = model(t3_full_prompt, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        past, final_logits = decode_tokens(t_ans3, past)
        sync_device(dev)
        s4 = time.perf_counter()

        return {
            "turn1_and_bad_ms": (s1 - s0) * 1000.0,
            "retry_recovery_and_t1_ms": (s2 - s1) * 1000.0,
            "turn2_ms": (s3 - s2) * 1000.0,
            "turn3_ms": (s4 - s3) * 1000.0,
            "total_ms": (s4 - s0) * 1000.0,
        }, final_logits

    def run_static_prefix_reuse() -> tuple[dict[str, float], torch.Tensor]:
        cache = StaticKVCache.from_model(
            model, batch_size=1, capacity=total_seq_len + 32, dtype=dtype, device=dev
        )
        sync_device(dev)
        s0 = time.perf_counter()
        # Turn 1 prompt + malformed generation
        model(t_p1, past_key_values=cache, use_cache=True, logits_to_keep=1)
        prompt_offset = cache.valid_length
        decode_tokens(t_bad1, cache)
        sync_device(dev)
        s1 = time.perf_counter()

        # Retry: O(1) 回滚，零重复 prefill，直接 decode t_c1
        cache.rollback_to(prompt_offset)
        decode_tokens(t_c1, cache)
        sync_device(dev)
        s2 = time.perf_counter()

        # Turn 2: 仅增量 prefill obs_delta (t_obs2)
        model(t_obs2, past_key_values=cache, use_cache=True, logits_to_keep=1)
        decode_tokens(t_c2, cache)
        sync_device(dev)
        s3 = time.perf_counter()

        # Turn 3: 仅增量 prefill obs_delta (t_obs3)
        model(t_obs3, past_key_values=cache, use_cache=True, logits_to_keep=1)
        _, final_logits = decode_tokens(t_ans3, cache)
        sync_device(dev)
        s4 = time.perf_counter()

        return {
            "turn1_and_bad_ms": (s1 - s0) * 1000.0,
            "retry_recovery_and_t1_ms": (s2 - s1) * 1000.0,
            "turn2_ms": (s3 - s2) * 1000.0,
            "turn3_ms": (s4 - s3) * 1000.0,
            "total_ms": (s4 - s0) * 1000.0,
        }, final_logits

    # 正确性预检查 + 预热
    for _ in range(warmup):
        _, base_logits = run_baseline_reprefill()
        _, static_logits = run_static_prefix_reuse()
    max_final_diff = float((base_logits - static_logits).abs().max().item())

    base_runs, static_runs = [], []
    for rep in range(repeats):
        if rep % 2 == 0:
            base_runs.append(run_baseline_reprefill()[0])
            static_runs.append(run_static_prefix_reuse()[0])
        else:
            static_runs.append(run_static_prefix_reuse()[0])
            base_runs.append(run_baseline_reprefill()[0])

    baseline_prefill_tokens = int(t_p1.shape[1] * 2 + t2_full_prompt.shape[1] + t3_full_prompt.shape[1])
    static_prefill_tokens = int(t_p1.shape[1] + t_obs2.shape[1] + t_obs3.shape[1])
    saved_pct = (1.0 - static_prefill_tokens / baseline_prefill_tokens) * 100.0

    base_total_med = statistics.median(r["total_ms"] for r in base_runs)
    static_total_med = statistics.median(r["total_ms"] for r in static_runs)

    result = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "dtype": str(dtype).replace("torch.", ""),
        "weights": "minimind-3 (64M Dense, L=8, H=768, Hkv=4)",
        "trajectory_tokens": {
            "turn1_prompt_with_6_tools": int(t_p1.shape[1]),
            "bad_turn1_rolled_back": int(t_bad1.shape[1]),
            "valid_turn1_call": int(t_c1.shape[1]),
            "turn2_obs_delta": int(t_obs2.shape[1]),
            "turn2_call": int(t_c2.shape[1]),
            "turn3_obs_delta": int(t_obs3.shape[1]),
            "turn3_answer": int(t_ans3.shape[1]),
            "final_sequence_len": total_seq_len,
        },
        "prefill_tokens": {
            "baseline_full_reprefill_tokens": baseline_prefill_tokens,
            "static_prefix_reuse_tokens": static_prefill_tokens,
            "saved_tokens": baseline_prefill_tokens - static_prefill_tokens,
            "saved_pct": round(saved_pct, 2),
        },
        "final_logits_max_abs_diff": max_final_diff,
        "baseline_medians_ms": {
            k: round(statistics.median(r[k] for r in base_runs), 4) for k in base_runs[0]
        },
        "static_reuse_medians_ms": {
            k: round(statistics.median(r[k] for r in static_runs), 4) for k in static_runs[0]
        },
        "end_to_end_speedup": round(base_total_med / static_total_med, 4) if static_total_med > 0 else 0.0,
        "raw_baseline_runs": base_runs,
        "raw_static_runs": static_runs,
    }
    (records_dir / "modified_agent_multiturn_cache.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniMind KV Cache & Multi-Turn Agent Benchmark")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", default=None, choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--records_dir", default=str(REPO_ROOT / "Mydocs" / "records"))
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但当前环境不可用 CUDA")

    chosen_dtype = args.dtype or ("float16" if args.device == "cuda" else "float32")
    dtype_map = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}
    dtype = dtype_map[chosen_dtype]
    records_dir = Path(args.records_dir)
    records_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [1/2] 运行单轮推理对照 (device={args.device}, dtype={chosen_dtype}) ===")
    base_doc, static_doc = run_single_turn_benchmarks(args.device, dtype, args.warmup, args.repeats, records_dir)
    for b_row, s_row in zip(base_doc["results"], static_doc["results"]):
        speedup = b_row["total_forward_ms_median"] / s_row["total_forward_ms_median"]
        print(
            f"  {b_row['workload']:>12} | dyn_total={b_row['total_forward_ms_median']:7.2f} ms "
            f"| static_total={s_row['total_forward_ms_median']:7.2f} ms | speedup={speedup:.2f}x"
        )

    print(f"\n=== [2/2] 运行多轮 Agent Tool-Call 前缀复用对照 (minimind-3) ===")
    agent_doc = run_agent_multiturn_benchmark(args.device, dtype, max(2, args.warmup - 1), max(5, args.repeats - 2), records_dir)
    print(
        f"  Prefill tokens: baseline={agent_doc['prefill_tokens']['baseline_full_reprefill_tokens']} "
        f"vs static={agent_doc['prefill_tokens']['static_prefix_reuse_tokens']} "
        f"(节省 {agent_doc['prefill_tokens']['saved_pct']}%)"
    )
    print(
        f"  Session total:  baseline={agent_doc['baseline_medians_ms']['total_ms']:.2f} ms "
        f"vs static={agent_doc['static_reuse_medians_ms']['total_ms']:.2f} ms "
        f"(加速 {agent_doc['end_to_end_speedup']:.2f}x, max_logits_diff={agent_doc['final_logits_max_abs_diff']:.6f})"
    )


if __name__ == "__main__":
    main()
