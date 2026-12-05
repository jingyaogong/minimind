"""Analyze Nsight Systems SQLite trial ranges with two separate timelines.

Host Runtime API categories partition each main-thread NVTX trial window.
GPU kernel/copy coverage is a separate, overlapping view; not SM utilization.
Kernel durations include arithmetic and device-memory accesses together.
"""

import argparse
from collections import Counter
import json
import sqlite3
from pathlib import Path


HOST_ORDER = ["synchronization_api", "memory_api", "launch_api", "other_cuda_api"]


def category(name):
    if any(word in name for word in ["cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize"]):
        return "synchronization_api"
    if "Memcpy" in name or "Memset" in name:
        return "memory_api"
    if "Launch" in name:
        return "launch_api"
    return "other_cuda_api"


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def duration(intervals):
    return sum(end - start for start, end in merge(intervals))


def intersection(a, b):
    a, b = merge(a), merge(b)
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def clip(items, start, end):
    return [(max(start, row["start"]), min(end, row["end"]))
            for row in items if row["start"] < end and row["end"] > start]


def host_partition(runtime, start, end):
    changes = [(start, None, 0), (end, None, 0)]
    for row in runtime:
        left, right = max(start, row["start"]), min(end, row["end"])
        if left < right:
            key = category(row["name"])
            changes.extend([(left, key, 1), (right, key, -1)])
    active = Counter()
    totals = Counter({key: 0 for key in HOST_ORDER + ["outside_cuda_runtime_api"]})
    previous = start
    for stamp, key, delta in sorted(changes, key=lambda value: value[0]):
        owner = next((k for k in HOST_ORDER if active[k]), "outside_cuda_runtime_api")
        totals[owner] += stamp - previous
        previous = stamp
        if key is not None:
            active[key] += delta
    assert sum(totals.values()) == end - start
    return dict(totals)


def analyze_window(window, runtime, kernels, copies, memsets):
    start, end = window["start"], window["end"]
    runtime = [r for r in runtime if r["globalTid"] == window["globalTid"]]
    calls = [r for r in runtime if r["start"] < end and r["end"] > start]
    kernel_ranges = clip(kernels, start, end)
    copy_ranges = clip(copies, start, end)
    memset_ranges = clip(memsets, start, end)
    launches = [r for r in calls if category(r["name"]) == "launch_api"]
    waits = [r for r in calls if category(r["name"]) == "synchronization_api"]
    selected_copies = [r for r in copies if r["start"] < end and r["end"] > start]
    return {"name": window["text"], "start_ns": start, "end_ns": end,
            "wall_ns": end - start, "host_partition_ns": host_partition(runtime, start, end),
            "kernel_union_ns": duration(kernel_ranges), "memcpy_union_ns": duration(copy_ranges),
            "memset_union_ns": duration(memset_ranges),
            "device_activity_union_ns": duration(kernel_ranges + copy_ranges + memset_ranges),
            "kernel_overlap_launch_api_ns": intersection(kernel_ranges, clip(launches, start, end)),
            "kernel_overlap_sync_api_ns": intersection(kernel_ranges, clip(waits, start, end)),
            "kernel_count": len(kernel_ranges), "memcpy_count": len(selected_copies),
            "memcpy_bytes": sum(r["bytes"] for r in selected_copies),
            "runtime_api_counts": dict(Counter(r["name"] for r in calls))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    database = sqlite3.connect(str(args.sqlite.resolve()))
    database.row_factory = sqlite3.Row
    tables = {r[0] for r in database.execute("select name from sqlite_master where type='table'")}
    windows = [dict(r) for r in database.execute("select start,end,globalTid,text from NVTX_EVENTS where text like 'trial_%' and end is not null order by start")]
    assert windows, "No marked trial windows"
    assert len({w["globalTid"] for w in windows}) == 1, "Expected one main thread"
    runtime = [dict(r) for r in database.execute("select r.start,r.end,r.globalTid,s.value as name from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id")]
    kernels = [dict(r) for r in database.execute("select k.start,k.end,k.globalPid,s.value as name from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id")]
    assert len({r["globalPid"] for r in kernels}) == 1, "Expected one target CUDA process"
    copies = [dict(r) for r in database.execute("select start,end,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY")] if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else []
    memsets = [dict(r) for r in database.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMSET")] if "CUPTI_ACTIVITY_KIND_MEMSET" in tables else []
    results = [analyze_window(w, runtime, kernels, copies, memsets) for w in windows]
    total_wall = sum(r["wall_ns"] for r in results)
    host_ns = {key: sum(r["host_partition_ns"][key] for r in results)
               for key in HOST_ORDER + ["outside_cuda_runtime_api"]}
    assert sum(host_ns.values()) == total_wall
    aggregate = {"trial_count": len(results), "wall_ms": total_wall / 1e6,
                 "host_partition_ms": {k: v / 1e6 for k, v in host_ns.items()},
                 "host_partition_pct": {k: 100 * v / total_wall for k, v in host_ns.items()}}
    for key in ["kernel_union_ns", "memcpy_union_ns", "memset_union_ns", "device_activity_union_ns",
                "kernel_overlap_launch_api_ns", "kernel_overlap_sync_api_ns"]:
        value = sum(r[key] for r in results)
        aggregate[key.replace("_ns", "_ms")] = value / 1e6
        aggregate[key.replace("_ns", "_pct_of_wall")] = 100 * value / total_wall
    for key in ["kernel_count", "memcpy_count", "memcpy_bytes"]:
        aggregate[key] = sum(r[key] for r in results)
    counter = Counter()
    for result in results:
        counter.update(result["runtime_api_counts"])
    aggregate["runtime_api_counts"] = dict(counter)
    kernel_names = {}
    for row in kernels:
        ns = sum(max(0, min(row["end"], w["end"]) - max(row["start"], w["start"])) for w in windows)
        if ns:
            data = kernel_names.setdefault(row["name"], {"duration_ns": 0, "calls": 0})
            data["duration_ns"] += ns
            data["calls"] += 1
    top = sorted(({"name": k, "duration_ms": v["duration_ns"] / 1e6, "calls": v["calls"]}
                  for k, v in kernel_names.items()), key=lambda r: r["duration_ms"], reverse=True)[:20]
    stages = []
    for window in windows:
        for stage in database.execute("select start,end,globalTid,text from NVTX_EVENTS where text in ('prefill','post_prefill') and start>=? and end<=?", (window["start"], window["end"])):
            stages.append(analyze_window(dict(stage), runtime, kernels, copies, memsets))
    report = {"scope": __doc__, "sqlite": str(args.sqlite.resolve()),
              "host_overlap_rule": "If Runtime API intervals nest, priority is sync, memory, launch, other; outside is the complement.",
              "limits": ["Host and GPU percentages are separate views and must not be added.",
                         "Kernel duration includes arithmetic and memory access; explicit memcpy is not all device memory access.",
                         "Outside Runtime API includes Python/ATen, scheduling gaps and instrumentation; not pure CPU work.",
                         "All percentages refer to traced runs, not the unprofiled benchmark."],
              "aggregate": aggregate, "windows": results, "stages": stages, "top_kernels": top}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    print(f"Saved: {args.output.resolve()}")
    database.close()


if __name__ == "__main__":
    main()
