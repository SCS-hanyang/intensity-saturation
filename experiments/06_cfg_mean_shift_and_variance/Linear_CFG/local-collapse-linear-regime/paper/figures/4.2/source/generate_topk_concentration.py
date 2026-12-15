#!/usr/bin/env python3
"""Generate the standalone cumulative top-K energy figure from local data."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SOURCE_DIR = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.2/source/generate_topk_concentration.py').parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SOURCE_DIR / "class_rank_fractions.npz")
    parser.add_argument("--output-dir", type=Path, default=SOURCE_DIR.parent)
    parser.add_argument("--topks", type=int, nargs="+", default=[1, 2, 4, 16])
    args = parser.parse_args()

    with np.load(args.data, allow_pickle=False) as data:
        sigmas = data["sigmas"]
        rank_fraction = data["rank_fraction"]

    if any(k < 1 or k > rank_fraction.shape[2] for k in args.topks):
        parser.error(f"Top-K values must be between 1 and {rank_fraction.shape[2]}")
    topks = np.asarray(args.topks)
    # Sum ranks within each class before computing class means and percentiles.
    fractions = np.stack([rank_fraction[:, :, :k].sum(axis=2) for k in topks], axis=2)
    means = fractions.mean(axis=0)
    lower, upper = np.percentile(fractions, [10, 90], axis=0)

    # Progress from purple to lime green in ascending K order.
    color_order = np.argsort(np.argsort(topks))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(topks))[color_order])
    steps = np.arange(len(sigmas))
    fig, ax = plt.subplots(figsize=(6.2, 4.5), constrained_layout=True)
    for k in args.topks:
        index = int(np.flatnonzero(topks == k)[0])
        color = colors[index]
        ax.plot(steps, means[:, index], color=color, label=f"top {k}")
        ax.fill_between(
            steps, lower[:, index], upper[:, index],
            color=color, alpha=0.12, linewidth=0,
        )

    ticks = np.unique(np.linspace(0, len(sigmas) - 1, 8).round().astype(int))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{sigmas[i]:.3g}" for i in ticks], rotation=35, ha="right")
    ax.set_xlabel(r"$\sigma$ (sampling direction $\rightarrow$)")
    ax.set_ylabel("fraction of total CFG energy")
    ax.set_yscale("linear")
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_title("Cumulative top-K energy (10–90% class band)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        path = args.output_dir / f"topk_concentration.{extension}"
        fig.savefig(path, dpi=190, bbox_inches="tight")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
