"""Real MiniMind numerical probes and a small fixed-token forward benchmark.

This is a teaching baseline, not a serving benchmark. No pretrained weights,
tokenizer, sampling, HTTP requests, training, or network access are involved.
"""

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def cache_bytes(cache):
    return sum(t.numel() * t.element_size() for pair in cache for t in pair)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def metadata(args, model):
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    source = ROOT / "model" / "model_minimind.py"
    weights_hash = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        weights_hash.update(name.encode())
        weights_hash.update(tensor.detach().cpu().float().contiguous().numpy().tobytes())
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": args.device,
        "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor(),
        "dtype": args.dtype,
        "cpu_threads": torch.get_num_threads(),
        "git_revision": revision,
        "model_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "probe_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_weights_sha256": weights_hash.hexdigest(),
        "seed": args.seed,
        "model_origin": "random_initialized_configurable_model",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32 if args.device == "cuda" else None,
        "attention": "manual" if args.backend == "manual" else "SDPA eligible prefill; cached steps use repository manual path",
    }


@torch.inference_mode()
def verify(model, tokens, args):
    """Compare real full forward with several cached partitionings."""
    full = model(tokens, use_cache=False).logits
    dtype = next(model.parameters()).dtype
    atol, rtol = (2e-5, 2e-4) if dtype == torch.float32 else (1e-2, 5e-2)
    length = tokens.shape[1]
    partitions = [[length], [length - 1, 1], [1] * length, [3, 2, length - 5]]
    cases = []
    for chunks in partitions:
        past, start, pieces = None, 0, []
        for width in chunks:
            out = model(tokens[:, start:start + width], past_key_values=past, use_cache=True)
            past = out.past_key_values
            pieces.append(out.logits)
            start += width
            expected_shape = (tokens.shape[0], start, model.config.num_key_value_heads, model.config.head_dim)
            assert all(tuple(t.shape) == expected_shape for pair in past for t in pair)
        incremental = torch.cat(pieces, dim=1)
        torch.testing.assert_close(incremental, full, atol=atol, rtol=rtol)
        expected_bytes = (2 * model.config.num_hidden_layers * tokens.shape[0] * length
                          * model.config.num_key_value_heads * model.config.head_dim * full.element_size())
        assert cache_bytes(past) == expected_bytes
        cases.append({"chunks": chunks, "max_abs_error": (incremental - full).abs().max().item(),
                      "cache_bytes": cache_bytes(past), "status": "PASS"})
    boundary = length // 2
    changed = tokens.clone()
    changed[:, boundary:] = (changed[:, boundary:] + 7) % model.config.vocab_size
    changed_logits = model(changed, use_cache=False).logits
    torch.testing.assert_close(full[:, :boundary], changed_logits[:, :boundary], atol=atol, rtol=rtol)
    cases.append({"case": "future_tokens_do_not_change_prefix_logits", "status": "PASS"})
    return {"status": "PASS", "scope": "un-padded random token batches; full and cached forward; no language-quality evaluation",
            "atol": atol, "rtol": rtol, "cases": cases}


@torch.inference_mode()
def one_trial(model, tokens, args, cached):
    device = tokens.device
    if device.type == "cuda":
        sync(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
    else:
        baseline = None
    sync(device)
    start = time.perf_counter()
    out = model(tokens[:, :args.prompt_len], use_cache=cached, logits_to_keep=1)
    sync(device)
    first_done = time.perf_counter()
    past = out.past_key_values if cached else None
    del out
    for step in range(args.new_tokens - 1):
        end = args.prompt_len + step + 1
        current = tokens[:, end - 1:end] if cached else tokens[:, :end]
        out = model(current, past_key_values=past, use_cache=cached, logits_to_keep=1)
        past = out.past_key_values if cached else None
        del out
    sync(device)
    last_done = time.perf_counter()
    prefill_s, after_s = first_done - start, last_done - first_done
    total_s = prefill_s + after_s
    return {
        "cached": cached,
        "prefill_forward_ms": 1000 * prefill_s,
        "post_prefill_forward_mean_ms": 1000 * after_s / (args.new_tokens - 1),
        "total_forward_ms": 1000 * total_s,
        "prediction_positions_per_s": args.batch_size * args.new_tokens / total_s,
        "cache_tensor_bytes": cache_bytes(past) if past else 0,
        "cuda_baseline_allocated_bytes": baseline,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
    }


def benchmark(model, tokens, args):
    for _ in range(args.warmup):
        one_trial(model, tokens, args, False)
        one_trial(model, tokens, args, True)
    rows = []
    for repetition in range(args.repeats):
        for cached in ([False, True] if repetition % 2 == 0 else [True, False]):
            row = one_trial(model, tokens, args, cached)
            row["repetition"] = repetition
            rows.append(row)
    summary = {}
    for cached in [False, True]:
        selected = [r for r in rows if r["cached"] == cached]
        summary["cache_on" if cached else "cache_off"] = {
            key + "_median": statistics.median(r[key] for r in selected)
            for key in ["prefill_forward_ms", "post_prefill_forward_mean_ms", "total_forward_ms", "prediction_positions_per_s"]
        }
    return {"scope": "fixed-token model forward only; NOT end-to-end TTFT, streaming TPOT, or service throughput",
            "timing": "perf_counter; CUDA synchronized at phase boundaries; output head keeps last position only",
            "warmup_per_condition": args.warmup, "repeats_per_condition": args.repeats,
            "summary": summary, "raw_trials": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["verify", "bench"], default="verify")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--backend", choices=["manual", "sdpa"], default="manual")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--layers", type=int, default=2, help="Decoder Block count; other model dimensions stay fixed")
    parser.add_argument("--hidden-size", type=int, default=64,
                        help="Model width; Q/KV heads stay 4/2, head_dim=width/4, FFN width=2*width")
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.batch_size, args.layers, args.hidden_size, args.prompt_len, args.threads, args.repeats) < 1 or args.new_tokens < 2 or args.warmup < 1:
        parser.error("positive dimensions/layers/repeats/threads, warmup>=1 and new-tokens>=2 are required")
    if args.hidden_size % 8 != 0:
        parser.error("hidden-size must be divisible by 8 (4 Q heads and even RoPE head_dim)")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this Python environment; use --device cpu or prepare a CUDA-enabled environment")
    if args.device == "cpu" and args.dtype != "float32":
        parser.error("this CPU teaching baseline requires float32")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    length = 13 if args.mode == "verify" else args.prompt_len + args.new_tokens - 1
    config_values = dict(hidden_size=args.hidden_size, num_hidden_layers=args.layers, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=args.hidden_size // 4, intermediate_size=2 * args.hidden_size,
                         vocab_size=128, max_position_embeddings=max(64, length + 1),
                         dropout=0.0, flash_attn=args.backend == "sdpa")
    model = MiniMindForCausalLM(MiniMindConfig(**config_values)).eval()
    model = model.to(device=args.device, dtype=getattr(torch, args.dtype))
    generator = torch.Generator().manual_seed(args.seed + 1)
    cpu_tokens = torch.randint(3, config_values["vocab_size"], (args.batch_size, length), generator=generator)
    tokens = cpu_tokens.to(args.device)
    report = {"schema_version": 1, "mode": args.mode, "environment": metadata(args, model),
              "model_config": config_values, "model_config_sha256": digest_json(config_values),
              "workload": {"token_ids": cpu_tokens.tolist(), "sha256": digest_json(cpu_tokens.tolist()),
                           "batch_size": args.batch_size, "prompt_length": args.prompt_len if args.mode == "bench" else None,
                           "prediction_steps": args.new_tokens if args.mode == "bench" else None}}
    report["result"] = verify(model, tokens, args) if args.mode == "verify" else benchmark(model, tokens, args)
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Saved: {args.output.resolve()}")
    print(json.dumps(report["result"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
