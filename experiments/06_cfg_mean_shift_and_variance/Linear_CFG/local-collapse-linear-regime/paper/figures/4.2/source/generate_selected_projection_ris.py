#!/usr/bin/env python3
"""Reproduce selected class-centered u1 RIS plots using the bundled data."""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


SOURCE_DIR = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.2/source/generate_selected_projection_ris.py').parent


def draw_arrows(ax, mean_shift, variance_difference, mean_scale, variance_scale):
    """Draw signed arrows using the supplied reference lengths."""
    style = dict(arrowstyle="->", color="black", lw=1.5,
                 mutation_scale=10, shrinkA=0, shrinkB=0)
    if mean_shift != 0:
        half_length = 0.14 * mean_scale * np.sign(mean_shift)
        ax.annotate("", xy=(0.5 + half_length, 0.84),
                    xytext=(0.5 - half_length, 0.84),
                    xycoords="axes fraction", arrowprops=style, zorder=10)
    if variance_difference != 0:
        half_length = 0.15 * variance_scale * np.sign(variance_difference)
        for x in (0.055, 0.945):
            ax.annotate("", xy=(x, 0.71 + half_length),
                        xytext=(x, 0.71 - half_length),
                        xycoords="axes fraction", arrowprops=style, zorder=10)


def draw_panel(ax, data, index):
    weights = data["weights"]
    colors = plt.cm.plasma(np.linspace(0.12, 0.88, len(weights) - 1))
    x = data["mean_z"][index, 0]
    for wi, weight in enumerate(weights):
        y = data["mean_coverage"][index, wi, 0]
        valid = np.isfinite(x) & np.isfinite(y)
        reference = np.isclose(weight, 1)
        ax.plot(x[valid], y[valid], color="#333333" if reference else colors[wi - 1],
                linestyle="--" if reference else "-", linewidth=1.3,
                marker="o", markersize=2, markeredgewidth=0,
                label=r"$w=1$ (reference)" if reference else rf"$w={weight:g}$")
    # The original u1 figure retains the y range computed over all five ranks.
    maximum = min(1.0, 1.04 * float(np.nanmax(data["mean_coverage"][index])))
    y_max = min(1.0, max(0.10, math.ceil(maximum * 10.0) / 10.0))
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(0, y_max)
    ax.set_yticks([0, y_max / 2, y_max])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for x_tail in (-2, 2):
        ax.axvline(x_tail, color="0.62", linestyle=":", linewidth=0.65)
    ax.grid(axis="y", alpha=0.13)
    ax.set_ylabel("Satu. Area")
    reference_index = int(np.flatnonzero(data["classes"] == 39)[0])
    draw_arrows(ax, data["mean_shift"][index], data["lambda_difference"][index],
                data["mean_shift_length_scale"][reference_index],
                data["lambda_difference_length_scale"][reference_index])


def save_plot(data, indices, output_stem):
    fig, axes = plt.subplots(len(indices), 1, figsize=(6.2, 2.25 * len(indices) + 0.65),
                             sharex=True, squeeze=False)
    for ax, index in zip(axes[:, 0], indices):
        draw_panel(ax, data, index)
    axes[-1, 0].set_xlabel(r"$u_1^\top(x_T-\mu_c)/\sigma_T$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.38 / fig.get_figheight()), h_pad=1.2)
    for extension in ("png", "pdf"):
        path = output_stem.with_suffix(f".{extension}")
        fig.savefig(path, dpi=190, bbox_inches="tight")
        print(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SOURCE_DIR / "selected_projection_ris.npz")
    parser.add_argument("--output-dir", type=Path, default=SOURCE_DIR.parent)
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, class_idx in enumerate(data["classes"]):
        save_plot(data, [index], args.output_dir / f"projection_ris_class_{class_idx:03d}")
    save_plot(data, list(range(len(data["classes"]))),
              args.output_dir / "projection_ris_classes_039_456_408")


if __name__ == "__main__":
    main()
