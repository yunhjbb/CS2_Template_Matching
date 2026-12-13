"""Generate the paired batch and streaming figure referenced by TM_EXPERIMENTS.md."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CPU_COLOR = "#a54813"
GPU_COLOR = "#17608d"
LIBRARY_COLOR = "#267155"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def plot_batch(axis, batch_run):
    cpu = {int(row["bin_ms"]): float(row["median_input_to_scores_ms"])
           for row in read(batch_run / "cpu_summary.csv")
           if row["case"] == "original" and row["cached_template"] == "True"}
    custom, libraries = {}, {}
    for row in read(batch_run / "summary.csv"):
        if row["case"] == "original":
            width = int(row["bin_ms"])
            group = libraries if row["variant"].startswith(("cublas_", "cusparse_")) else custom
            group[width] = min(float(row["median_input_to_scores_ms"]), group.get(width, float("inf")))
    centers = np.arange(3)
    series = (("CPU", CPU_COLOR, -0.24, cpu), ("Custom CUDA", GPU_COLOR, 0, custom),
              ("Best GPU library", LIBRARY_COLOR, 0.24, libraries))
    for label, color, offset, times in series:
        values = [times[width] for width in (5, 25, 250)]
        xs = centers + offset
        axis.scatter(xs, values, s=55, color=color, label=label, zorder=3)
        for x, value in zip(xs, values):
            axis.annotate(f"{value:.2f}", (x, value), xytext=(0, 8), textcoords="offset points",
                          ha="center", color=color, fontsize=10)
    axis.set_title("Batched, fixed templates cached", loc="left", fontweight="bold", pad=13)
    axis.set(yscale="log", ylim=(0.10, 15), xlim=(-0.48, 2.48), ylabel="Input to output (ms)", xlabel="Bin width (ms)")
    axis.set_xticks(centers, ("5", "25", "250"))
    axis.legend(loc="upper right", frameon=False)


def latencies(runspace, runs, variant):
    points = {}
    for run in runs:
        for row in read(runspace / run / "summary.csv"):
            if row["variant"] == variant:
                neurons = int(row["case"].split("_")[1])
                points.setdefault(neurons, []).append(float(row["p50_service_us"]))
    return points


def plot_scale(axis, runspace):
    pairs = (
        (("tm_streaming_native.kFfRoi", "tm_streaming_native.KKJmpv", "tm_streaming_native.BmIpb7", "tm_streaming_native.jdB9Lq"),
         "cpu_native_2", CPU_COLOR, "CPU, 2 threads"),
        (("tm_streaming.rkPiHQ", "tm_streaming.FwW7Gj", "tm_streaming.UsF3GC", "tm_streaming.v2e8FF"),
         "sparse_graph", GPU_COLOR, "Sparse GPU Graph"),
    )
    for runs, variant, color, label in pairs:
        points = latencies(runspace, runs, variant)
        counts = sorted(points)
        mids = [np.mean(points[n]) for n in counts]
        axis.fill_between(counts, [min(points[n]) for n in counts], [max(points[n]) for n in counts],
                          color=color, alpha=0.14, linewidth=0)
        axis.plot(counts, mids, "o-", color=color, linewidth=1.8, markersize=4, label=label)
    cpu4 = latencies(runspace, ("tm_streaming_native.zP3Mnc", "tm_streaming_native.6lawnV"), "cpu_native_4")
    axis.scatter(sorted(cpu4), [np.mean(cpu4[n]) for n in sorted(cpu4)], marker="s", facecolors="white",
                 edgecolors=CPU_COLOR, linewidths=1.7, s=45, label="CPU, 4 threads (separate run)", zorder=4)
    axis.set_title("Streaming, one bin at a time", loc="left", fontweight="bold", pad=13)
    axis.set(xlabel="Poisson-resampled neurons, 5 ms bins", ylabel="Median service time (µs)", ylim=(0, 81))
    axis.set_xticks((65, 260, 390, 520, 650))
    axis.legend(loc="upper left", frameon=False, fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-run", default="tm_tiled_paired.zQhQpi", help="Batch results directory inside runspace")
    args = parser.parse_args()
    figure, (batch, scale) = plt.subplots(1, 2, figsize=(11.8, 4.8), gridspec_kw={"width_ratios": (1, 1.28)})
    figure.subplots_adjust(left=0.085, right=0.975, top=0.79, bottom=0.22, wspace=0.37)
    figure.suptitle("Template Matching on CPU and TITAN RTX", fontsize=18, fontweight="bold", x=0.085, ha="left")
    for axis in (batch, scale):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dfe5e9", linewidth=0.8)
        axis.spines[["right", "top"]].set_visible(False)
    plot_batch(batch, args.runspace / args.batch_run)
    plot_scale(scale, args.runspace)
    figure.text(0.085, 0.075, "Left: 65 recorded neurons. Caching setup is timed separately.\n"
                            "Right: unpaced replay. Lines average two seed medians; bands show their range.",
                fontsize=9, color="#48535b")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
