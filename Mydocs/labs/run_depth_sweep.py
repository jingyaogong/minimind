"""Sequential CPU/CUDA depth comparison using the existing MiniMind probe.

Only depth changes: hidden=64, Q/KV heads=4/2, batch=1, float32,
prompt=128, prediction steps=32, manual attention, one CPU thread.
Every depth/device passes verify before its benchmark. This is a forward
experiment on randomly initialized models, not a language-quality evaluation.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_probe(probe, folder, depth, device, mode):
    output = folder / f"layers_{depth}_{device}_{mode}.json"
    command = [sys.executable, str(probe), "--mode", mode, "--device", device,
               "--layers", str(depth), "--dtype", "float32", "--backend", "manual",
               "--batch-size", "1", "--prompt-len", "128", "--new-tokens", "32",
               "--threads", "1", "--warmup", "3", "--repeats", "7",
               "--output", str(output)]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(f"Probe failed: {command}\n{completed.stdout}\n{completed.stderr}")
    return read_json(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if any(depth < 1 for depth in args.layers) or len(set(args.layers)) != len(args.layers):
        parser.error("layers must contain distinct positive integers")
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    probe = Path(__file__).with_name("probe_model.py")
    rows = []
    input_hash = None
    for index, depth in enumerate(args.layers):
        reports = {}
        # All subprocesses run sequentially; vary device order across depths.
        for device in (["cpu", "cuda"] if index % 2 == 0 else ["cuda", "cpu"]):
            print(f"layers={depth} device={device}: verifying", flush=True)
            verification = run_probe(probe, folder, depth, device, "verify")
            assert verification["result"]["status"] == "PASS"
            print(f"layers={depth} device={device}: benchmarking", flush=True)
            report = run_probe(probe, folder, depth, device, "bench")
            reports[device] = report
            workload_hash = report["workload"]["sha256"]
            if input_hash is None:
                input_hash = workload_hash
            assert workload_hash == input_hash, "Input changed between depths/devices"
            assert report["model_config"]["num_hidden_layers"] == depth
            assert verification["environment"]["model_weights_sha256"] == report["environment"]["model_weights_sha256"]
            for cached in [False, True]:
                raw = [r for r in report["result"]["raw_trials"] if r["cached"] == cached]
                assert len(raw) == 7 and sorted(r["repetition"] for r in raw) == list(range(7))
                expected_bytes = 2 * depth * 1 * 159 * 2 * 16 * 4 if cached else 0
                assert all(r["cache_tensor_bytes"] == expected_bytes for r in raw)
                summary = report["result"]["summary"]["cache_on" if cached else "cache_off"]
                rows.append({"layers": depth, "device": device, "cached": cached,
                             **summary,
                             "total_forward_ms_min": min(r["total_forward_ms"] for r in raw),
                             "total_forward_ms_max": max(r["total_forward_ms"] for r in raw),
                             "cache_tensor_bytes": expected_bytes})
        cpu, gpu = reports["cpu"], reports["cuda"]
        assert cpu["model_config"] == gpu["model_config"]
        assert cpu["workload"] == gpu["workload"]
        for key in ["model_weights_sha256", "model_source_sha256", "probe_source_sha256",
                    "torch", "transformers", "dtype", "cpu_threads"]:
            assert cpu["environment"][key] == gpu["environment"][key], key
    summary_path = folder / "summary.json"
    summary_path.write_text(json.dumps({"scope": __doc__, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    with (folder / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
