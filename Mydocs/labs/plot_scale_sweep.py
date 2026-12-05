"""Plot saved width/batch results without rerunning the experiment."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def panel(ax, rows, xkey, metric, xlabel, ylabel, title, ranges=False):
    for device, color in [("cpu", "#2563eb"), ("cuda", "#d97706")]:
        for cached in [False, True]:
            selected = sorted((r for r in rows if r["device"] == device and r["cached"] == cached),
                              key=lambda r: r[xkey])
            if not selected:
                continue
            x = [r[xkey] for r in selected]
            y = [r[metric] for r in selected]
            ax.plot(x, y, marker="o", color=color, linestyle="-" if cached else "--",
                    label=f"{'CPU' if device == 'cpu' else 'GPU'} / cache {'on' if cached else 'off'}")
            if ranges:
                ax.fill_between(x, [r["total_forward_ms_min"] for r in selected],
                                [r["total_forward_ms_max"] for r in selected], color=color, alpha=0.08)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.set_xticks(sorted({r[xkey] for r in rows}))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--cached-only", action="store_true", help="Focus on the cache-on device comparison")
    args = parser.parse_args()
    result = json.loads(args.summary.read_text(encoding="utf-8"))
    if args.cached_only:
        result["rows"] = [r for r in result["rows"] if r["cached"]]
    width_rows = [r for r in result["rows"] if r["batch_size"] == 1 and r["hidden_size"] in result["widths"]]
    batch_rows = [r for r in result["rows"] if r["hidden_size"] == result["batch_hidden"] and r["batch_size"] in result["batches"]]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    panel(axes[0, 0], width_rows, "hidden_size", "total_forward_ms_median", "Hidden size", "Total forward (ms)",
          "Width sweep / batch=1", ranges=True)
    panel(axes[0, 1], batch_rows, "batch_size", "total_forward_ms_median", "Batch size", "Total forward (ms)",
          f"Batch sweep / hidden={result['batch_hidden']}", ranges=True)
    panel(axes[1, 0], width_rows, "hidden_size", "post_prefill_forward_mean_ms_median", "Hidden size",
          "Post-prefill forward mean (ms)", "Width sweep / subsequent forward")
    panel(axes[1, 1], batch_rows, "batch_size", "prediction_positions_per_s_median", "Batch size",
          "Prediction positions / second", "Batch sweep / fixed-token throughput")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    fig.supxlabel(f"{result['layers']} Decoder Blocks | CPU: 1 thread | GPU: RTX 4060 | float32, manual attention | prompt=128, steps=32\n"
                  "3 warmups + 7 repeats; medians; shaded total-time panels: min-max (not confidence intervals)",
                  fontsize=10)
    for suffix in ["png", "svg"]:
        stem = "scale_sweep_cached" if args.cached_only else "scale_sweep"
        output = args.summary.with_name(f"{stem}.{suffix}")
        fig.savefig(output, dpi=160)
        print(f"Saved: {output.resolve()}")
    plt.close(fig)


if __name__ == "__main__":
    main()
