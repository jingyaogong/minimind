"""Plot host and GPU percentages as separate, overlapping timeline views."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def lane(ax, parts, title):
    left = 0
    for label, value, color in parts:
        ax.barh(0, value, left=left, color=color, height=0.45,
                label=f"{label}: {value:.3f}%")
        if value > 5:
            ax.text(left + value / 2, 0, f"{value:.2f}%", ha="center", va="center", fontsize=10)
        left += value
    assert abs(left - 100) < 1e-6
    ax.set(xlim=(0, 100), yticks=[], title=title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    result = json.loads(args.analysis.read_text(encoding="utf-8"))["aggregate"]
    host = result["host_partition_pct"]
    kernel = result["kernel_union_pct_of_wall"]
    copy = result["memcpy_union_pct_of_wall"]
    active = result["device_activity_union_pct_of_wall"]
    assert result["memset_union_ms"] == 0
    assert abs(active - kernel - copy) < 1e-6, "Kernel/copy overlap requires a different GPU partition"
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8))
    lane(axes[0], [("Outside CUDA Runtime API", host["outside_cuda_runtime_api"], "#cbd5e1"),
                   ("Launch API", host["launch_api"], "#f59e0b"),
                   ("Memory API", host["memory_api"], "#8b5cf6"),
                   ("Sync API", host["synchronization_api"], "#ef4444"),
                   ("Other CUDA API", host["other_cuda_api"], "#60a5fa")],
         "Host main-thread view: categories partition 100%")
    lane(axes[1], [("Kernel execution (compute + memory)", kernel, "#34d399"),
                   ("Explicit memcpy", copy, "#8b5cf6"),
                   ("No traced GPU activity from target", 100 - active, "#e2e8f0")],
         "GPU activity view: overlaps the host view; not SM utilization")
    fig.suptitle("Nsight Systems / L8 H64 B1 / cache on", fontsize=14)
    fig.subplots_adjust(hspace=1.5, top=0.87, bottom=0.22)
    fig.text(0.5, 0.02,
             f"All values: % of marked wall time. 3 trials: {result['wall_ms']:.2f} ms. CPU/GPU percentages must NOT be added.\n"
             "Outside Runtime API includes Python/ATen, scheduling gaps and tracing overhead.\n"
             "Profiled timings differ from the unprofiled benchmark; memory inside kernels is not separated.",
             ha="center", fontsize=9)
    for suffix in ["png", "svg"]:
        output = args.analysis.with_name(f"forward_profile.{suffix}")
        fig.savefig(output, dpi=160)
        print(f"Saved: {output.resolve()}")
    plt.close(fig)


if __name__ == "__main__":
    main()
