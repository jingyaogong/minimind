"""NVTX/cudaProfilerApi target for Nsight Systems; no model implementation changes.

Run --capture none in a plain process for baseline timing. Run --capture nsys
under Nsight Systems to trace three marked trials after warmup. Kernel time
includes both arithmetic and memory access; this target does not separate them.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import probe_model as probe


@torch.inference_mode()
def marked_trial(model, tokens, args, index):
    torch.cuda.synchronize()
    cached = args.cache == "on"
    with torch.cuda.nvtx.range(f"trial_{index}"):
        start = time.perf_counter()
        with torch.cuda.nvtx.range("prefill"):
            out = model(tokens[:, :args.prompt_len], use_cache=cached, logits_to_keep=1)
            with torch.cuda.nvtx.range("boundary_sync"):
                torch.cuda.synchronize()
        first_done = time.perf_counter()
        past = out.past_key_values if cached else None
        del out
        with torch.cuda.nvtx.range("post_prefill"):
            for step in range(args.new_tokens - 1):
                end = args.prompt_len + step + 1
                current = tokens[:, end - 1:end] if cached else tokens[:, :end]
                out = model(current, past_key_values=past, use_cache=cached, logits_to_keep=1)
                past = out.past_key_values if cached else None
            with torch.cuda.nvtx.range("boundary_sync"):
                torch.cuda.synchronize()
        last_done = time.perf_counter()
        last_logits = out.logits
        row = {"prefill_forward_ms": 1000 * (first_done - start),
               "post_prefill_forward_mean_ms": 1000 * (last_done - first_done) / (args.new_tokens - 1),
               "total_forward_ms": 1000 * (last_done - start),
               "cache_tensor_bytes": probe.cache_bytes(past) if past else 0}
    return row, last_logits


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", choices=["none", "nsys"], default="none")
    parser.add_argument("--cache", choices=["on", "off"], default="on")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.device, args.dtype, args.backend = "cuda", "float32", "manual"
    args.prompt_len, args.new_tokens, args.seed, args.warmup = 128, 32, 42, 3
    args.trials = args.trials or (3 if args.capture == "nsys" else 7)
    if min(args.layers, args.hidden_size, args.batch_size, args.trials) < 1 or args.hidden_size % 8:
        parser.error("positive dimensions/trials and width divisible by 8 required")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    length = args.prompt_len + args.new_tokens - 1
    values = dict(hidden_size=args.hidden_size, num_hidden_layers=args.layers, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=args.hidden_size // 4, intermediate_size=2 * args.hidden_size,
                  vocab_size=128, max_position_embeddings=length + 1, dropout=0.0, flash_attn=False)
    model = probe.MiniMindForCausalLM(probe.MiniMindConfig(**values)).eval().cuda()
    generator = torch.Generator().manual_seed(args.seed + 1)
    tokens = torch.randint(3, 128, (args.batch_size, length), generator=generator).cuda()
    environment = probe.metadata(args, model)
    verification = probe.verify(model, tokens[:, :13], args)
    reference = model(tokens, use_cache=False, logits_to_keep=1).logits
    for _ in range(args.warmup):
        probe.one_trial(model, tokens, args, False)
        probe.one_trial(model, tokens, args, True)
    torch.cuda.synchronize()
    rows = []
    if args.capture == "nsys":
        torch.cuda.cudart().cudaProfilerStart()
        try:
            for index in range(args.trials):
                row, last_logits = marked_trial(model, tokens, args, index)
                rows.append(row)
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        torch.testing.assert_close(last_logits, reference, atol=2e-5, rtol=2e-4)
    else:
        for _ in range(args.trials):
            rows.append(probe.one_trial(model, tokens, args, args.cache == "on"))
    report = {"scope": __doc__, "capture": args.capture, "cache": args.cache,
              "environment": environment, "config": values,
              "workload": {"batch": args.batch_size, "prompt": args.prompt_len,
                           "prediction_steps": args.new_tokens, "seed": args.seed,
                           "token_ids": tokens.cpu().tolist(), "warmup_per_cache_condition": args.warmup},
              "verification": verification, "raw_trials": rows,
              "total_forward_ms_median": statistics.median(r["total_forward_ms"] for r in rows)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {args.output.resolve()}")
    print(f"capture={args.capture} cache={args.cache} total_ms_median={report['total_forward_ms_median']:.3f}")


if __name__ == "__main__":
    main()
