"""Fixed-depth width and batch sweeps; CPU/CUDA, cache on/off, float32.

Q/KV heads=4/2, head_dim=hidden/4, FFN=2*hidden. Fixed prompt=128,
prediction steps=32, one CPU thread, manual attention, random weights.
All jobs run sequentially. Every configuration/device verifies before timing.
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


def run_probe(folder, depth, hidden, batch, device, mode):
    output = folder / f"L{depth}_H{hidden}_B{batch}_{device}_{mode}.json"
    command = [sys.executable, str(Path(__file__).with_name("probe_model.py")),
               "--mode", mode, "--device", device, "--layers", str(depth),
               "--hidden-size", str(hidden), "--batch-size", str(batch),
               "--dtype", "float32", "--backend", "manual", "--threads", "1",
               "--prompt-len", "128", "--new-tokens", "32", "--warmup", "3",
               "--repeats", "7", "--output", str(output)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Probe failed: {command}\n{result.stdout}\n{result.stderr}")
    return json.loads(output.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--widths", type=int, nargs="+", default=[64, 256, 768])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--batch-hidden", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.layers < 1 or any(v < 1 for v in args.batches):
        parser.error("positive layers and batches required")
    if any(h < 8 or h % 8 for h in [*args.widths, args.batch_hidden]):
        parser.error("widths must be positive multiples of 8")
    if len(set(args.widths)) != len(args.widths) or len(set(args.batches)) != len(args.batches):
        parser.error("duplicate widths/batches are not allowed")
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    # The shared H256/B1 point is measured once and used in both groups.
    configurations = list(dict.fromkeys([(h, 1) for h in args.widths]
                                        + [(args.batch_hidden, b) for b in args.batches]))
    rows = []
    tokens_by_batch = {}
    weights_by_width = {}
    for index, (hidden, batch) in enumerate(configurations):
        pair = {}
        for device in (["cpu", "cuda"] if index % 2 == 0 else ["cuda", "cpu"]):
            label = f"L={args.layers} H={hidden} B={batch} {device}"
            print(f"{label}: verifying", flush=True)
            verified = run_probe(folder, args.layers, hidden, batch, device, "verify")
            assert verified["result"]["status"] == "PASS"
            print(f"{label}: benchmarking", flush=True)
            report = run_probe(folder, args.layers, hidden, batch, device, "bench")
            pair[device] = report
            assert verified["environment"]["model_weights_sha256"] == report["environment"]["model_weights_sha256"]
            tokens = report["workload"]["token_ids"]
            if batch in tokens_by_batch:
                assert tokens == tokens_by_batch[batch]
            tokens_by_batch[batch] = tokens
            weights = report["environment"]["model_weights_sha256"]
            if hidden in weights_by_width:
                assert weights == weights_by_width[hidden], "Batch sweep changed weights"
            weights_by_width[hidden] = weights
            config = report["model_config"]
            assert (config["num_hidden_layers"], config["hidden_size"], config["head_dim"],
                    config["intermediate_size"]) == (args.layers, hidden, hidden // 4, 2 * hidden)
            for cached in [False, True]:
                raw = [r for r in report["result"]["raw_trials"] if r["cached"] == cached]
                assert len(raw) == 7 and sorted(r["repetition"] for r in raw) == list(range(7))
                expected_bytes = 2 * args.layers * batch * 159 * 2 * (hidden // 4) * 4 if cached else 0
                assert all(r["cache_tensor_bytes"] == expected_bytes for r in raw)
                summary = report["result"]["summary"]["cache_on" if cached else "cache_off"]
                for key in ["prefill_forward_ms", "post_prefill_forward_mean_ms", "total_forward_ms",
                            "prediction_positions_per_s"]:
                    assert summary[key + "_median"] == statistics.median(r[key] for r in raw)
                rows.append({"layers": args.layers, "hidden_size": hidden, "batch_size": batch,
                             "device": device, "cached": cached, **summary,
                             "total_forward_ms_min": min(r["total_forward_ms"] for r in raw),
                             "total_forward_ms_max": max(r["total_forward_ms"] for r in raw),
                             "cache_tensor_bytes": expected_bytes,
                             "parameter_count": report["environment"]["parameter_count"]})
            print(f"{label}: complete", flush=True)
        cpu, gpu = pair["cpu"], pair["cuda"]
        assert cpu["model_config"] == gpu["model_config"] and cpu["workload"] == gpu["workload"]
        for key in ["model_weights_sha256", "model_source_sha256", "probe_source_sha256", "torch",
                    "transformers", "dtype", "cpu_threads", "float32_matmul_precision"]:
            assert cpu["environment"][key] == gpu["environment"][key], key
    # Batch increases add sequences, while preserving every existing sequence.
    largest = tokens_by_batch[max(tokens_by_batch)]
    assert all(tokens == largest[:batch] for batch, tokens in tokens_by_batch.items())
    result = {"scope": __doc__, "layers": args.layers, "widths": args.widths,
              "batches": args.batches, "batch_hidden": args.batch_hidden, "rows": rows}
    summary_path = folder / "summary.json"
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (folder / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
