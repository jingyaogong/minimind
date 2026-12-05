"""StaticKVCache 数值一致性与边界条件自动化验收脚本（9 项核心用例）。

覆盖：
1. 首次 prefill 等价性
2. 单 token 自回归 decode 等价性
3. 带历史的多 token chunk 前向等价性与未来信息隔离
4. 多 batch 请求间缓存隔离
5. 恰好写满容量的边界写入与读取
6. 超出容量的写入拒绝与原子性保护（不污染既有缓存）
7. reset 后复用隔离（无残留脏 KV 泄漏）
8. 不同 GQA KV head 数下的形状、字节数与数值验证
9. 多轮 Agent Tool-Call 场景：前缀复用 + 错格式 O(1) 回滚 + 多 token Observation 增量前向
"""

from __future__ import annotations

import argparse
import json
import platform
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


def build_test_model(
    *,
    hidden_size: int = 64,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 4,
    vocab_size: int = 128,
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
    seed: int = 42,
) -> MiniMindForCausalLM:
    torch.manual_seed(seed)
    cfg = MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        vocab_size=vocab_size,
        dropout=0.0,
    )
    model = MiniMindForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    enable_static_kv_cache(model)
    return model


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 2e-5, 2e-4
    return 1e-2, 5e-2


def _run_chunked(model: MiniMindForCausalLM, tokens: torch.Tensor, chunks: list[int], capacity: int) -> tuple[torch.Tensor, StaticKVCache]:
    dtype = next(model.parameters()).dtype
    cache = StaticKVCache.from_model(model, batch_size=tokens.shape[0], capacity=capacity, dtype=dtype, device=tokens.device)
    pieces = []
    start = 0
    for width in chunks:
        out = model(tokens[:, start : start + width], past_key_values=cache, use_cache=True)
        pieces.append(out.logits)
        start += width
        assert cache.valid_length == start, f"valid_length mismatch: expected {start}, got {cache.valid_length}"
    return torch.cat(pieces, dim=1), cache


@torch.inference_mode()
def case_01_prefill_equivalence(model: MiniMindForCausalLM, tokens: torch.Tensor, atol: float, rtol: float) -> dict[str, Any]:
    full = model(tokens, use_cache=False).logits
    inc, cache = _run_chunked(model, tokens, [tokens.shape[1]], capacity=tokens.shape[1])
    torch.testing.assert_close(inc, full, atol=atol, rtol=rtol)
    return {
        "name": "case_01_prefill_equivalence",
        "status": "PASS",
        "valid_length": cache.valid_length,
        "max_abs_error": float((inc - full).abs().max().item()),
    }


@torch.inference_mode()
def case_02_single_token_decode(model: MiniMindForCausalLM, tokens: torch.Tensor, atol: float, rtol: float) -> dict[str, Any]:
    full = model(tokens, use_cache=False).logits
    length = tokens.shape[1]
    inc, cache = _run_chunked(model, tokens, [1] * length, capacity=length)
    torch.testing.assert_close(inc, full, atol=atol, rtol=rtol)
    return {
        "name": "case_02_single_token_decode",
        "status": "PASS",
        "steps": length,
        "max_abs_error": float((inc - full).abs().max().item()),
    }


@torch.inference_mode()
def case_03_chunk_with_history(model: MiniMindForCausalLM, tokens: torch.Tensor, atol: float, rtol: float) -> dict[str, Any]:
    full = model(tokens, use_cache=False).logits
    length = tokens.shape[1]
    schedules = [[3, 2, length - 5], [5, 4, length - 9]]
    max_err = 0.0
    for chunks in schedules:
        inc, _ = _run_chunked(model, tokens, chunks, capacity=length)
        torch.testing.assert_close(inc, full, atol=atol, rtol=rtol)
        max_err = max(max_err, float((inc - full).abs().max().item()))

    # 因果隔离校验：篡改最后 3 个未来 token，前置 chunk 输出必须完全不受影响
    boundary = length - 3
    changed = tokens.clone()
    changed[:, boundary:] = (changed[:, boundary:] + 17) % model.config.vocab_size
    inc_orig, _ = _run_chunked(model, tokens, [5, boundary - 5, 3], capacity=length)
    inc_mod, _ = _run_chunked(model, changed, [5, boundary - 5, 3], capacity=length)
    prefix_diff = float((inc_orig[:, :boundary] - inc_mod[:, :boundary]).abs().max().item())
    assert prefix_diff == 0.0, f"未来 token 泄露导致前缀变化: {prefix_diff}"

    return {
        "name": "case_03_chunk_with_history",
        "status": "PASS",
        "schedules": schedules,
        "max_abs_error": max_err,
        "future_leakage_diff": prefix_diff,
    }


@torch.inference_mode()
def case_04_batch_isolation(model: MiniMindForCausalLM, tokens: torch.Tensor, atol: float, rtol: float) -> dict[str, Any]:
    assert tokens.shape[0] >= 2
    tokens_mod = tokens.clone()
    tokens_mod[1] = (tokens_mod[1] + 29) % model.config.vocab_size
    logits_a, _ = _run_chunked(model, tokens, [6, tokens.shape[1] - 6], capacity=tokens.shape[1])
    logits_b, _ = _run_chunked(model, tokens_mod, [6, tokens.shape[1] - 6], capacity=tokens.shape[1])
    batch0_diff = float((logits_a[0] - logits_b[0]).abs().max().item())
    batch1_diff = float((logits_a[1] - logits_b[1]).abs().max().item())
    assert batch0_diff <= atol, f"样本 1 修改污染了样本 0: diff={batch0_diff}"
    assert batch1_diff > 1e-3, "样本 1 自身修改未体现"
    return {
        "name": "case_04_batch_isolation",
        "status": "PASS",
        "batch0_max_diff": batch0_diff,
        "batch1_max_diff": batch1_diff,
    }


@torch.inference_mode()
def case_05_exact_capacity(model: MiniMindForCausalLM, tokens: torch.Tensor, atol: float, rtol: float) -> dict[str, Any]:
    length = tokens.shape[1]
    full = model(tokens, use_cache=False).logits
    inc, cache = _run_chunked(model, tokens, [8, length - 8], capacity=length)
    assert cache.valid_length == cache.capacity == length
    torch.testing.assert_close(inc[:, -1:], full[:, -1:], atol=atol, rtol=rtol)
    return {
        "name": "case_05_exact_capacity",
        "status": "PASS",
        "capacity": cache.capacity,
        "valid_length": cache.valid_length,
        "last_pos_abs_error": float((inc[:, -1:] - full[:, -1:]).abs().max().item()),
    }


@torch.inference_mode()
def case_06_overflow_rejection(model: MiniMindForCausalLM, tokens: torch.Tensor, _atol: float, _rtol: float) -> dict[str, Any]:
    dtype = next(model.parameters()).dtype
    cache = StaticKVCache.from_model(model, batch_size=tokens.shape[0], capacity=13, dtype=dtype, device=tokens.device)
    model(tokens[:, :12], past_key_values=cache, use_cache=True)
    k_before = cache[0].get_valid()[0].clone()
    v_before = cache[0].get_valid()[1].clone()

    raised = False
    err_msg = ""
    try:
        model(tokens[:, 12:14], past_key_values=cache, use_cache=True)
    except ValueError as exc:
        raised = True
        err_msg = str(exc)

    assert raised, "超出容量时未抛出 ValueError"
    assert cache.valid_length == 12, f"溢出异常后 valid_length 被破坏: {cache.valid_length}"
    k_after, v_after = cache[0].get_valid()
    assert torch.equal(k_before, k_after) and torch.equal(v_before, v_after), "溢出失败时污染了既有 KV 数据"
    return {
        "name": "case_06_overflow_rejection",
        "status": "PASS",
        "valid_length_after_error": cache.valid_length,
        "error_message": err_msg,
    }


@torch.inference_mode()
def case_07_reset_reuse_isolation(model: MiniMindForCausalLM, tokens: torch.Tensor, atol: float, rtol: float) -> dict[str, Any]:
    dtype = next(model.parameters()).dtype
    device = tokens.device
    cache = StaticKVCache.from_model(model, batch_size=tokens.shape[0], capacity=16, dtype=dtype, device=device)

    # 先写满 13 个 token（留下 13 个位置的历史残留），再 reset
    model(tokens[:, :13], past_key_values=cache, use_cache=True)
    cache.reset()
    assert cache.valid_length == 0

    new_seq = torch.randint(0, model.config.vocab_size, (tokens.shape[0], 7), device=device)
    reused_out = model(new_seq[:, :4], past_key_values=cache, use_cache=True).logits
    reused_out = torch.cat([reused_out, model(new_seq[:, 4:7], past_key_values=cache, use_cache=True).logits], dim=1)

    fresh_cache = StaticKVCache.from_model(model, batch_size=tokens.shape[0], capacity=16, dtype=dtype, device=device)
    fresh_out = model(new_seq[:, :4], past_key_values=fresh_cache, use_cache=True).logits
    fresh_out = torch.cat([fresh_out, model(new_seq[:, 4:7], past_key_values=fresh_cache, use_cache=True).logits], dim=1)

    reuse_diff = float((reused_out - fresh_out).abs().max().item())
    assert reuse_diff <= 1e-6, f"reset 复用后与全新缓存结果不一致: diff={reuse_diff}"
    return {
        "name": "case_07_reset_reuse_isolation",
        "status": "PASS",
        "reuse_vs_fresh_max_diff": reuse_diff,
    }


@torch.inference_mode()
def case_08_gqa_head_mapping(dtype: torch.dtype, device: str) -> dict[str, Any]:
    atol, rtol = _tolerances(dtype)
    sub_results = []
    for hkv in (1, 2, 4):
        m = build_test_model(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=hkv,
            dtype=dtype,
            device=device,
        )
        tokens = torch.randint(0, 128, (2, 11), device=device)
        full = m(tokens, use_cache=False).logits
        inc, cache = _run_chunked(m, tokens, [7, 4], capacity=16)
        torch.testing.assert_close(inc, full, atol=atol, rtol=rtol)

        expected_shape = (2, 11, hkv, m.config.head_dim)
        k0, v0 = cache[0].get_valid()
        assert tuple(k0.shape) == expected_shape and tuple(v0.shape) == expected_shape
        expected_bytes = 2 * 2 * 2 * 11 * hkv * m.config.head_dim * k0.element_size()
        assert cache.valid_bytes() == expected_bytes
        sub_results.append(
            {
                "kv_heads": hkv,
                "valid_shape": list(expected_shape),
                "valid_bytes": cache.valid_bytes(),
                "max_abs_error": float((inc - full).abs().max().item()),
            }
        )
    return {
        "name": "case_08_gqa_head_mapping",
        "status": "PASS",
        "configs": sub_results,
    }


@torch.inference_mode()
def case_09_agent_multiturn_prefix_reuse_and_rollback(model: MiniMindForCausalLM, dtype: torch.dtype, device: str) -> dict[str, Any]:
    atol, rtol = _tolerances(dtype)
    torch.manual_seed(2026)
    prompt = torch.randint(0, model.config.vocab_size, (1, 10), device=device)
    bad_turn1 = torch.randint(0, model.config.vocab_size, (1, 6), device=device)
    valid_turn1 = torch.randint(0, model.config.vocab_size, (1, 5), device=device)
    obs_delta = torch.randint(0, model.config.vocab_size, (1, 7), device=device)
    turn2_answer = torch.randint(0, model.config.vocab_size, (1, 4), device=device)

    cache = StaticKVCache.from_model(model, batch_size=1, capacity=32, dtype=dtype, device=device)
    # 1. Prefill System+User prompt
    out_prompt = model(prompt, past_key_values=cache, use_cache=True).logits
    prompt_len = cache.valid_length
    assert prompt_len == 10

    # 2. 模拟第 1 轮生成出畸形 JSON tool_call（污染了后 6 个槽位）
    _ = model(bad_turn1, past_key_values=cache, use_cache=True)
    assert cache.valid_length == 16

    # 3. O(1) 回滚至 prompt 边界并重放正确第 1 轮生成
    cache.rollback_to(prompt_len)
    assert cache.valid_length == 10
    out_t1 = model(valid_turn1, past_key_values=cache, use_cache=True).logits
    assert cache.valid_length == 15

    # 4. 多 token Tool Observation 增量 prefill + 第 2 轮最终回答
    out_obs = model(obs_delta, past_key_values=cache, use_cache=True).logits
    assert cache.valid_length == 22
    out_t2 = model(turn2_answer, past_key_values=cache, use_cache=True).logits
    assert cache.valid_length == 26

    inc_logits = torch.cat([out_prompt, out_t1, out_obs, out_t2], dim=1)
    clean_trajectory = torch.cat([prompt, valid_turn1, obs_delta, turn2_answer], dim=1)
    full_logits = model(clean_trajectory, use_cache=False).logits
    torch.testing.assert_close(inc_logits, full_logits, atol=atol, rtol=rtol)

    return {
        "name": "case_09_agent_multiturn_prefix_reuse_and_rollback",
        "status": "PASS",
        "clean_trajectory_len": int(clean_trajectory.shape[1]),
        "rolled_back_tokens": 6,
        "max_abs_error": float((inc_logits - full_logits).abs().max().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="StaticKVCache 9-case verification")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "Mydocs" / "records" / "static_cache_verification.json"),
        help="JSON output path",
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但当前环境不可用 CUDA")

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]
    atol, rtol = _tolerances(dtype)

    model = build_test_model(hidden_size=64, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, dtype=dtype, device=args.device)
    torch.manual_seed(123)
    tokens_b2 = torch.randint(0, model.config.vocab_size, (2, 13), device=args.device)
    tokens_b2_long = torch.randint(0, model.config.vocab_size, (2, 14), device=args.device)

    results = [
        case_01_prefill_equivalence(model, tokens_b2, atol, rtol),
        case_02_single_token_decode(model, tokens_b2, atol, rtol),
        case_03_chunk_with_history(model, tokens_b2, atol, rtol),
        case_04_batch_isolation(model, tokens_b2, atol, rtol),
        case_05_exact_capacity(model, tokens_b2, atol, rtol),
        case_06_overflow_rejection(model, tokens_b2_long, atol, rtol),
        case_07_reset_reuse_isolation(model, tokens_b2, atol, rtol),
        case_08_gqa_head_mapping(dtype, args.device),
        case_09_agent_multiturn_prefix_reuse_and_rollback(model, dtype, args.device),
    ]

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": args.device,
        "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor(),
        "dtype": args.dtype,
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r["status"] == "PASS"),
        "results": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[{args.device.upper()} | {args.dtype}] StaticKVCache 验收结果: {report['passed_cases']}/{report['total_cases']} PASS")
    for r in results:
        print(f"  - {r['name']}: {r['status']}")
    print(f"详细报告已写入: {out_path}")


if __name__ == "__main__":
    main()
