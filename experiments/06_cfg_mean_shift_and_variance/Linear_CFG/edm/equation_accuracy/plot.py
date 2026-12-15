#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CHECKPOINTS, RESULTS_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    return parser.parse_args()


def line_with_ci(ax, frame: pd.DataFrame, value: str, label: str) -> None:
    frame = frame.sort_values("stored_weight")
    x = frame["stored_weight"].to_numpy()
    y = frame[f"{value}_macro"].to_numpy()
    low = frame.get(f"{value}_macro_ci_low", pd.Series(np.nan, index=frame.index)).to_numpy()
    high = frame.get(f"{value}_macro_ci_high", pd.Series(np.nan, index=frame.index)).to_numpy()
    ax.plot(x, y, marker="o", label=label)
    if np.isfinite(low).any() and np.isfinite(high).any():
        ax.fill_between(x, low, high, alpha=0.16)


def plot_variance_direction(variance: pd.DataFrame, out: Path) -> None:
    frame = variance[variance["subset"] == "all_modes"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, checkpoint in zip(axes, ("sigma_low", "final")):
        for scope, label in (("all", "all 12,288 PCs"), ("top10", "top 10 PCs")):
            selected = frame[(frame.scope == scope) & (frame.checkpoint == checkpoint)]
            line_with_ci(ax, selected, "balanced_accuracy", label)
        ax.axhline(0.5, color="0.4", linestyle="--", linewidth=1)
        ax.set_title(checkpoint)
        ax.set_xlabel("stored CFG weight w")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("class-macro balanced accuracy")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_variance_magnitude(variance: pd.DataFrame, out: Path) -> None:
    frame = variance[variance["subset"] == "all_modes"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for col, checkpoint in enumerate(("sigma_low", "final")):
        for scope, label in (("all", "all 12,288 PCs"), ("top10", "top 10 PCs")):
            selected = frame[(frame.scope == scope) & (frame.checkpoint == checkpoint)]
            line_with_ci(axes[0, col], selected, "theory_r2_zero", label)
            line_with_ci(axes[1, col], selected, "median_multiplicative_error", label)
        axes[0, col].axhline(0, color="0.4", linestyle="--", linewidth=1)
        axes[0, col].set_title(checkpoint)
        axes[1, col].set_xlabel("stored CFG weight w")
        axes[0, col].grid(alpha=0.25); axes[1, col].grid(alpha=0.25)
    axes[0, 0].set_ylabel(r"theory $R^2_0$")
    axes[1, 0].set_ylabel("median multiplicative error")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_predicted_empirical(top10: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, top10.stored_weight.nunique()))
    for ax, checkpoint in zip(axes, ("sigma_low", "final")):
        part = top10[top10.checkpoint == checkpoint]
        for color, (weight, group) in zip(colors, part.groupby("stored_weight")):
            ax.scatter(
                np.log(group.predicted_std_ratio), np.log(group.empirical_std_ratio),
                s=7, alpha=0.25, color=color, label=f"w={weight:g}", rasterized=True,
            )
        values = np.concatenate([
            np.log(part.predicted_std_ratio.to_numpy()),
            np.log(part.empirical_std_ratio.to_numpy()),
        ])
        lo, hi = np.nanquantile(values, [0.005, 0.995])
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
        ax.set_title(checkpoint)
        ax.set_xlabel("predicted log std ratio")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("empirical log std ratio")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_mean(mean: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for col, checkpoint in enumerate(("sigma_low", "final")):
        for scope, label in (("all", "all 12,288 PCs"), ("top10", "top 10 PCs")):
            selected = mean[(mean.scope == scope) & (mean.checkpoint == checkpoint)]
            line_with_ci(axes[0, col], selected, "signed_cosine", label)
            line_with_ci(axes[1, col], selected, "profile_cosine", label)
        axes[0, col].axhline(0, color="0.4", linestyle="--", linewidth=1)
        axes[0, col].set_title(checkpoint)
        axes[1, col].set_xlabel("stored CFG weight w")
        axes[0, col].grid(alpha=0.25); axes[1, col].grid(alpha=0.25)
    axes[0, 0].set_ylabel("mean-shift signed cosine")
    axes[1, 0].set_ylabel("mean energy-profile cosine")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_leakage(top10: pd.DataFrame, out: Path) -> None:
    frame = top10.copy()
    frame["leakage_bin"] = pd.qcut(
        frame.unconditional_eigenvector_leakage, 5, labels=False, duplicates="drop"
    )
    grouped = frame.groupby(["checkpoint", "stored_weight", "leakage_bin"], as_index=False).agg(
        direction_accuracy=("variance_direction_agreement", "mean"),
        leakage=("unconditional_eigenvector_leakage", "mean"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, checkpoint in zip(axes, ("sigma_low", "final")):
        part = grouped[grouped.checkpoint == checkpoint]
        for weight, group in part.groupby("stored_weight"):
            ax.plot(group.leakage, group.direction_accuracy, marker="o", label=f"w={weight:g}")
        ax.axhline(0.5, color="0.4", linestyle="--", linewidth=1)
        ax.set_title(checkpoint)
        ax.set_xlabel("unconditional eigenvector leakage")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("top-10 direction accuracy")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_top10_ranks(rank_summary: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, checkpoint in zip(axes, ("sigma_low", "final")):
        part = rank_summary[
            (rank_summary.checkpoint == checkpoint)
            & (rank_summary.stored_weight.isin([2.0, 5.0, 10.0]))
        ]
        for weight, group in part.groupby("stored_weight"):
            group = group.sort_values("rank")
            ax.plot(group["rank"], group["direction_accuracy"], marker="o", label=f"w={weight:g}")
            ax.fill_between(
                group["rank"], group["direction_accuracy_ci_low"],
                group["direction_accuracy_ci_high"], alpha=0.14,
            )
        ax.axhline(0.5, color="0.4", linestyle="--", linewidth=1)
        ax.set_title(checkpoint)
        ax.set_xlabel("conditional eigenvector rank")
        ax.set_xticks(range(1, 11))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("direction accuracy across 47 classes")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_top10_pcwise_h_direction(
    top10: pd.DataFrame,
    out: Path,
    checkpoints: tuple[str, ...] = ("sigma_low", "final"),
    checkpoint_labels: dict[str, str] | None = None,
) -> None:
    if checkpoint_labels is None:
        checkpoint_labels = {}
    weights = np.sort(top10["stored_weight"].unique())
    ranks = np.arange(1, 11)
    fig, axes = plt.subplots(
        len(checkpoints), 2, figsize=(16, 5 * len(checkpoints)),
        sharex=True, sharey=True, squeeze=False,
    )
    groups = (
        ("h > 1", lambda frame: frame["h"] > 1.0, lambda frame: frame["empirical_variance_ratio"] > 1.0),
        ("h < 1", lambda frame: frame["h"] < 1.0, lambda frame: frame["empirical_variance_ratio"] < 1.0),
    )
    image = None
    for row, checkpoint in enumerate(checkpoints):
        checkpoint_frame = top10[top10["checkpoint"] == checkpoint]
        for col, (label, select_h, expected_empirical) in enumerate(groups):
            ax = axes[row, col]
            accuracy = np.full((weights.size, ranks.size), np.nan, dtype=np.float64)
            counts = np.zeros_like(accuracy, dtype=np.int64)
            for weight_index, weight in enumerate(weights):
                for rank_index, rank in enumerate(ranks):
                    cell = checkpoint_frame[
                        (checkpoint_frame["stored_weight"] == weight)
                        & (checkpoint_frame["rank"] == rank)
                    ]
                    cell = cell[select_h(cell)]
                    counts[weight_index, rank_index] = len(cell)
                    if len(cell):
                        accuracy[weight_index, rank_index] = expected_empirical(cell).mean()
            image = ax.imshow(accuracy, vmin=0.0, vmax=1.0, cmap="RdYlGn", aspect="auto")
            for weight_index in range(weights.size):
                for rank_index in range(ranks.size):
                    value = accuracy[weight_index, rank_index]
                    if np.isfinite(value):
                        color = "white" if value < 0.25 or value > 0.82 else "black"
                        ax.text(
                            rank_index, weight_index,
                            f"{value:.2f}\n({counts[weight_index, rank_index]})",
                            ha="center", va="center", fontsize=6.5, color=color,
                        )
            checkpoint_label = checkpoint_labels.get(checkpoint, checkpoint)
            ax.set_title(f"{checkpoint_label} | {label}: expected empirical direction")
            ax.set_xticks(np.arange(ranks.size), labels=ranks)
            ax.set_yticks(np.arange(weights.size), labels=[f"{weight:g}" for weight in weights])
            ax.set_xlabel("conditional PC rank")
            if col == 0:
                ax.set_ylabel("stored CFG weight w")
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.025)
        colorbar.set_label("fraction of classes with the expected variance direction")
    fig.suptitle("PC-wise check of h sign versus empirical variance change\ncell text: accuracy (number of classes)")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_all_pcwise_h_direction(per_class: Path, out: Path) -> None:
    paths = sorted(per_class.glob("class_*.npz"), key=lambda path: int(path.stem.split("_")[-1]))
    if not paths:
        raise FileNotFoundError(f"no per-class outputs found in {per_class}")
    with np.load(paths[0], allow_pickle=False) as first:
        weights = np.asarray(first["weights"], dtype=np.float64)
        n_pcs = int(first["lambda_c"].size)
    guided_indices = np.flatnonzero(~np.isclose(weights, 1.0))
    baseline_index = int(np.flatnonzero(np.isclose(weights, 1.0))[0])
    numerators = np.zeros((2, 2, guided_indices.size, n_pcs), dtype=np.float64)
    denominators = np.zeros_like(numerators)
    for path in paths:
        with np.load(path, allow_pickle=False) as record:
            empirical_variance = np.asarray(record["empirical_variance"], dtype=np.float64)
            log_h = np.asarray(record["log_h"], dtype=np.float64)
        for checkpoint_index in range(2):
            predicted_increase = log_h[checkpoint_index] > 0.0
            predicted_decrease = log_h[checkpoint_index] < 0.0
            baseline = empirical_variance[checkpoint_index, baseline_index]
            for output_weight_index, record_weight_index in enumerate(guided_indices):
                empirical_increase = empirical_variance[
                    checkpoint_index, record_weight_index
                ] > baseline
                numerators[checkpoint_index, 0, output_weight_index] += (
                    predicted_increase & empirical_increase
                )
                denominators[checkpoint_index, 0, output_weight_index] += predicted_increase
                numerators[checkpoint_index, 1, output_weight_index] += (
                    predicted_decrease & ~empirical_increase
                )
                denominators[checkpoint_index, 1, output_weight_index] += predicted_decrease
    with np.errstate(invalid="ignore", divide="ignore"):
        accuracy = numerators / denominators
    fig, axes = plt.subplots(2, 2, figsize=(18, 9), sharex=True, sharey=True)
    cmap = plt.colormaps["RdYlGn"].copy()
    cmap.set_bad("white")
    tick_labels = [1, 2000, 4000, 6000, 8000, 10000, n_pcs]
    tick_positions = [value - 1 for value in tick_labels]
    image = None
    for row, checkpoint in enumerate(CHECKPOINTS):
        for col, label in enumerate(("h > 1: empirical variance increased", "h < 1: empirical variance decreased")):
            ax = axes[row, col]
            image = ax.imshow(
                accuracy[row, col], vmin=0.0, vmax=1.0, cmap=cmap, aspect="auto",
                interpolation="nearest", rasterized=True,
            )
            ax.axvline(9.5, color="black", linestyle="--", linewidth=0.8)
            ax.set_title(f"{checkpoint} | {label}")
            ax.set_xticks(tick_positions, labels=tick_labels)
            ax.set_yticks(
                np.arange(guided_indices.size),
                labels=[f"{weights[index]:g}" for index in guided_indices],
            )
            ax.set_xlabel("conditional PC rank (top-10 boundary shown by dashed line)")
            if col == 0:
                ax.set_ylabel("stored CFG weight w")
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.025)
        colorbar.set_label("fraction of classes with the expected variance direction")
    fig.suptitle(
        f"All {n_pcs:,} PCs: h sign versus empirical variance change | white: no class in h group"
    )
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_markdown(variance: pd.DataFrame, mean: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Equation-accuracy result summary", "",
        "Stored weights use `D_uc + w(D_c-D_uc)`; the paper coefficient is `gamma=w-1`.", "",
        "## Variance: class-macro results", "",
        "| scope | checkpoint | w | balanced accuracy | Spearman | theory R2_0 | median multiplicative error |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    selected = variance[variance["subset"] == "all_modes"].sort_values(
        ["scope", "checkpoint", "stored_weight"]
    )
    for _, row in selected.iterrows():
        lines.append(
            f"| {row.scope} | {row.checkpoint} | {row.stored_weight:g} | "
            f"{row.balanced_accuracy_macro:.4f} | {row.spearman_macro:.4f} | "
            f"{row.theory_r2_zero_macro:.4f} | {row.median_multiplicative_error_macro:.4f} |"
        )
    lines += [
        "", "## Mean: class-macro results", "",
        "| scope | checkpoint | w | signed cosine | energy-profile cosine | weighted sign agreement |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in mean.sort_values(["scope", "checkpoint", "stored_weight"]).iterrows():
        lines.append(
            f"| {row.scope} | {row.checkpoint} | {row.stored_weight:g} | "
            f"{row.signed_cosine_macro:.4f} | {row.profile_cosine_macro:.4f} | "
            f"{row.energy_weighted_sign_agreement_macro:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    tables = args.results_root / "tables"
    figures = args.results_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    variance = pd.read_csv(tables / "variance_summary.csv")
    mean = pd.read_csv(tables / "mean_summary.csv")
    top10 = pd.read_csv(tables / "top10_per_mode.csv")
    rank_summary = pd.read_csv(tables / "top10_rank_summary.csv")
    plot_variance_direction(variance, figures / "variance_direction_accuracy.png")
    plot_variance_magnitude(variance, figures / "variance_magnitude_accuracy.png")
    plot_predicted_empirical(top10, figures / "top10_predicted_vs_empirical_std_ratio.png")
    plot_mean(mean, figures / "mean_alignment.png")
    plot_leakage(top10, figures / "top10_accuracy_vs_cpc_leakage.png")
    plot_top10_ranks(rank_summary, figures / "top10_rankwise_direction_accuracy.png")
    plot_top10_pcwise_h_direction(top10, figures / "top10_pcwise_h_direction.png")
    plot_all_pcwise_h_direction(
        args.results_root / "per_class", figures / "all_pcwise_h_direction.png"
    )
    write_markdown(variance, mean, args.results_root / "summary.md")


if __name__ == "__main__":
    main()
