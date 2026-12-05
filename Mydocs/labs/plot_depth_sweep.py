"""Plot the saved depth sweep (requires matplotlib); does not rerun benchmarks."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.summary.read_text(encoding="utf-8"))["rows"]
    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    for device, color in [("cpu", "#2563eb"), ("cuda", "#d97706")]:
        for cached in [False, True]:
            selected = sorted((r for r in rows if r["device"] == device and r["cached"] == cached),
                              key=lambda r: r["layers"])
            x = [r["layers"] for r in selected]
            y = [r["total_forward_ms_median"] for r in selected]
            label = f"{'CPU' if device == 'cpu' else 'GPU'} / cache {'on' if cached else 'off'}"
            ax.plot(x, y, marker="o", color=color, linestyle="-" if cached else "--", label=label)
            ax.fill_between(x, [r["total_forward_ms_min"] for r in selected],
                            [r["total_forward_ms_max"] for r in selected], color=color, alpha=0.08)
    ax.set(title="Model depth vs forward time (hidden size = 64)",
           xlabel="Decoder Blocks", ylabel="Total forward time (ms)")
    ax.set_xticks(sorted({r["layers"] for r in rows}))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.supxlabel("CPU: 1 thread | GPU: RTX 4060 | float32 | B=1, prompt=128, steps=32\n"
                  "3 warmups + 7 repeats; lines: median; shaded: min-max (not confidence intervals)",
                  fontsize=9)
    for suffix in ["png", "svg"]:
        output = args.summary.with_name(f"depth_sweep.{suffix}")
        fig.savefig(output, dpi=180)
        print(f"Saved: {output.resolve()}")
    plt.close(fig)


if __name__ == "__main__":
    main()
