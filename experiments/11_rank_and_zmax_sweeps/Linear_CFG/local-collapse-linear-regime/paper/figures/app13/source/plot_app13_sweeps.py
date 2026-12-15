"""Generate the metric-wise PC and z_max sweep figures for Appendix 13."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/user-app13-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SOURCE_DIR = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app13/source/plot_app13_sweeps.py').parent
OUTPUT_DIR = SOURCE_DIR.parent
PC_RANGES = ["0-0", "0-1", "0-2", "0-3", "0-4"]
Z_MAX_VALUES = [1.0, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#222222"]
METRICS = [
    ("fid", "FID"),
    ("fd_dinov2", "FD_DINOv2"),
    ("kid_x1000", "KID"),
    ("precision", "precision"),
    ("recall", "recall"),
    ("eca10", "ECA10"),
    ("saturation", "HSV_saturation"),
]


def load_data():
    with (SOURCE_DIR / "sweep_metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    numeric_fields = {"fd_dinov2", "fid", "z_max", "kid_x1000", "precision", "recall", "eca10", "saturation"}
    for row in rows:
        for field in numeric_fields:
            row[field] = float(row[field])
    with (SOURCE_DIR / "cfg_only_baseline.json").open() as handle:
        baseline = json.load(handle)
    return rows, baseline


def configure_axis(ax, metric, values, baseline, orientation):
    ax.axhline(baseline[metric], color="#555555", linestyle="--", label="CFG-only")
    all_values = [baseline[metric], *values]
    padding = max((max(all_values) - min(all_values)) * 0.12, 0.0001)
    ax.set_ylim(min(all_values) - padding, max(all_values) + padding)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=13)
    if orientation == "zmaxsweep":
        ax.set_xticks(Z_MAX_VALUES)
        ax.set_xlabel("z_max", fontsize=15)
        ax.tick_params(axis="x", labelrotation=45)
    else:
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("number of leading eigenvectors", fontsize=15)


def save_figure(fig, stem):
    for extension in ("png", "pdf"):
        fig.savefig(
            OUTPUT_DIR / f"{stem}.{extension}",
            dpi=160,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def plot_metric(rows, baseline, metric, filename_metric, orientation):
    lookup = {(row["pcs"], row["z_max"]): row for row in rows}
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    if orientation == "zmaxsweep":
        for pc_range, color in zip(PC_RANGES, COLORS):
            values = [lookup[(pc_range, z_max)][metric] for z_max in Z_MAX_VALUES]
            ax.plot(Z_MAX_VALUES, values, "o-", color=color, label=f"r={PC_RANGES.index(pc_range) + 1}", markersize=4)
    else:
        for z_max, color in zip(Z_MAX_VALUES, COLORS):
            values = [lookup[(pc_range, z_max)][metric] for pc_range in PC_RANGES]
            ax.plot(
                range(1, 6),
                values,
                "o-",
                color=color,
                label=f"z_max={z_max:g}",
                markersize=4,
            )

    metric_values = [row[metric] for row in rows]
    configure_axis(ax, metric, metric_values, baseline, orientation)
    if metric in {"kid_x1000", "fd_dinov2"}:
        handles, labels = ax.get_legend_handles_labels()
        columns = 3 if orientation == "zmaxsweep" else 4
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=columns,
            frameon=False,
            fontsize=11.7,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.86])
    else:
        fig.tight_layout()
    save_figure(fig, f"{orientation}_{filename_metric}")


def main():
    rows, baseline = load_data()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    for metric, filename_metric in METRICS:
        for orientation in ("pcsweep", "zmaxsweep"):
            plot_metric(rows, baseline, metric, filename_metric, orientation)


if __name__ == "__main__":
    main()
