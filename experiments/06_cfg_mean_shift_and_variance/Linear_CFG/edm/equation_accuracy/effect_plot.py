#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from common import RESULTS_ROOT


DEFAULT_INPUT_ROOT = RESULTS_ROOT / "effect_size_analysis"
SELECTED_WEIGHTS = (2.0, 5.0, 10.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    return parser.parse_args()


def matrix_for(
    frame: pd.DataFrame, checkpoint: str, metric: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = frame[frame.checkpoint == checkpoint]
    weights = np.sort(selected.stored_weight.unique())
    ranks = np.sort(selected["rank"].unique())
    matrix = (
        selected.pivot(index="stored_weight", columns="rank", values=metric)
        .reindex(index=weights, columns=ranks)
        .to_numpy(dtype=np.float64)
    )
    return weights, ranks, matrix


def positive_norm(values: np.ndarray) -> LogNorm:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite) & (finite > 0)]
    if finite.size == 0:
        return LogNorm(vmin=1e-8, vmax=1.0)
    lower = max(float(np.quantile(finite, 0.01)), 1e-10)
    upper = max(float(np.quantile(finite, 0.995)), lower * 10.0)
    return LogNorm(vmin=lower, vmax=upper)


def plot_all_pc_relative_change(rank: pd.DataFrame, out: Path) -> None:
    metrics = (
        ("median_abs_mean_shift_standardized", "|mean shift| / baseline std"),
        ("median_abs_empirical_std_change", "|empirical std change|"),
        ("median_kl_symmetric_bias_corrected", "bias-corrected symmetric KL"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(19, 9), sharex=True, sharey=True)
    for row, checkpoint in enumerate(("sigma_low", "final")):
        for col, (metric, label) in enumerate(metrics):
            weights, ranks, matrix = matrix_for(rank, checkpoint, metric)
            image = axes[row, col].imshow(
                np.maximum(matrix, 1e-12),
                cmap="viridis",
                norm=positive_norm(matrix),
                aspect="auto",
                interpolation="nearest",
                rasterized=True,
            )
            axes[row, col].set_title(f"{checkpoint} | {label}")
            axes[row, col].set_yticks(
                np.arange(weights.size), labels=[f"{weight:g}" for weight in weights]
            )
            tick_labels = [1, 2000, 4000, 6000, 8000, 10000, int(ranks.max())]
            axes[row, col].set_xticks(
                [value - 1 for value in tick_labels], labels=tick_labels
            )
            axes[row, col].set_xlabel("conditional PC rank")
            if col == 0:
                axes[row, col].set_ylabel("stored CFG weight w")
            colorbar = fig.colorbar(image, ax=axes[row, col], fraction=0.035, pad=0.02)
            colorbar.set_label(label)
    fig.suptitle("PC-wise distribution change relative to the w=1 baseline")
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_top10_relative_change(rank: pd.DataFrame, out: Path) -> None:
    frame = rank[rank["rank"] <= 10]
    metrics = (
        ("median_abs_mean_shift_standardized", "|mean shift| / baseline std", ".3f"),
        ("median_abs_empirical_std_change", "|empirical std change|", ".3f"),
        ("median_kl_symmetric_bias_corrected", "bias-corrected symmetric KL", ".2e"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
    for row, checkpoint in enumerate(("sigma_low", "final")):
        for col, (metric, label, value_format) in enumerate(metrics):
            weights, ranks, matrix = matrix_for(frame, checkpoint, metric)
            image = axes[row, col].imshow(
                np.maximum(matrix, 1e-12),
                cmap="viridis",
                norm=positive_norm(matrix),
                aspect="auto",
            )
            for weight_index in range(weights.size):
                for rank_index in range(ranks.size):
                    value = matrix[weight_index, rank_index]
                    text_value = format(value, value_format)
                    axes[row, col].text(
                        rank_index,
                        weight_index,
                        text_value,
                        ha="center",
                        va="center",
                        fontsize=6.2,
                        color="white" if value > np.nanmedian(matrix) else "black",
                    )
            axes[row, col].set_title(f"{checkpoint} | {label}")
            axes[row, col].set_xticks(np.arange(ranks.size), labels=ranks)
            axes[row, col].set_yticks(
                np.arange(weights.size), labels=[f"{weight:g}" for weight in weights]
            )
            axes[row, col].set_xlabel("conditional PC rank")
            if col == 0:
                axes[row, col].set_ylabel("stored CFG weight w")
            fig.colorbar(image, ax=axes[row, col], fraction=0.045, pad=0.02)
    fig.suptitle("Top-10 PC distribution change relative to the w=1 baseline")
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


def rolling(values: np.ndarray, window: int = 101) -> np.ndarray:
    return (
        pd.Series(np.asarray(values, dtype=np.float64))
        .rolling(window, center=True, min_periods=max(5, window // 5))
        .median()
        .to_numpy()
    )


def plot_effect_vs_noise(rank: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True, sharey=True)
    for row, checkpoint in enumerate(("sigma_low", "final")):
        for col, weight in enumerate(SELECTED_WEIGHTS):
            frame = rank[
                (rank.checkpoint == checkpoint) & (rank.stored_weight == weight)
            ].sort_values("rank")
            x = frame["rank"].to_numpy(dtype=np.float64)
            axes[row, col].plot(
                x,
                rolling(frame.median_abs_predicted_std_change.to_numpy()),
                label="predicted |std change|",
            )
            axes[row, col].plot(
                x,
                rolling(frame.median_abs_empirical_std_change.to_numpy()),
                label="empirical |std change|",
            )
            axes[row, col].plot(
                x,
                rolling(0.5 * frame.median_log_variance_se.to_numpy()),
                label="jackknife std-noise scale",
            )
            axes[row, col].set_xscale("log")
            axes[row, col].set_yscale("log")
            axes[row, col].set_title(f"{checkpoint} | w={weight:g}")
            axes[row, col].set_xlabel("conditional PC rank")
            axes[row, col].grid(alpha=0.2, which="both")
    axes[0, 0].set_ylabel("101-PC rolling median")
    axes[1, 0].set_ylabel("101-PC rolling median")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Predicted and empirical scale effects versus finite-sample noise")
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_bin_accuracy(
    frame: pd.DataFrame,
    order: list[str],
    title: str,
    xlabel: str,
    out: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, checkpoint in zip(axes, ("sigma_low", "final")):
        for weight in SELECTED_WEIGHTS:
            selected = frame[
                (frame.checkpoint == checkpoint) & (frame.stored_weight == weight)
            ].copy()
            selected["bin"] = pd.Categorical(selected["bin"], categories=order, ordered=True)
            selected = selected.sort_values("bin")
            ax.plot(
                range(len(selected)),
                selected.direction_accuracy_macro,
                marker="o",
                label=f"all, w={weight:g}",
            )
            ax.plot(
                range(len(selected)),
                selected.resolved_direction_accuracy_macro,
                marker="x",
                linestyle="--",
                label=f"resolved, w={weight:g}",
            )
        ax.axhline(0.5, color="0.4", linestyle=":", linewidth=1)
        ax.set_xticks(range(len(order)), labels=order, rotation=20)
        ax.set_title(checkpoint)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("class-macro direction accuracy")
    axes[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle(title)
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_resolved_by_rank(rank_bins: pd.DataFrame, out: Path) -> None:
    order = ["1-10", "11-100", "101-1000", "1001-4096", "4097-12288"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, checkpoint in zip(axes, ("sigma_low", "final")):
        for weight in SELECTED_WEIGHTS:
            selected = rank_bins[
                (rank_bins.checkpoint == checkpoint)
                & (rank_bins.stored_weight == weight)
            ].copy()
            selected["bin"] = pd.Categorical(selected["bin"], categories=order, ordered=True)
            selected = selected.sort_values("bin")
            ax.plot(
                range(len(selected)),
                selected.resolved_fraction_macro,
                marker="o",
                label=f"w={weight:g}",
            )
        ax.set_xticks(range(len(order)), labels=order, rotation=20)
        ax.set_title(checkpoint)
        ax.set_xlabel("conditional PC-rank bin")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("class-macro resolved fraction")
    axes[0].legend(frameon=False)
    fig.suptitle("Fraction of variance changes resolved by paired block jackknife")
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_kl_components(rank: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True, sharey=True)
    for row, checkpoint in enumerate(("sigma_low", "final")):
        for col, weight in enumerate(SELECTED_WEIGHTS):
            frame = rank[
                (rank.checkpoint == checkpoint) & (rank.stored_weight == weight)
            ].sort_values("rank")
            x = frame["rank"].to_numpy(dtype=np.float64)
            axes[row, col].plot(
                x, rolling(frame.median_kl_mean.to_numpy()), label="mean KL"
            )
            axes[row, col].plot(
                x, rolling(frame.median_kl_variance.to_numpy()), label="variance KL"
            )
            axes[row, col].plot(
                x,
                rolling(frame.median_kl_symmetric_bias_corrected.to_numpy()),
                label="symmetric KL (bias-corrected)",
            )
            axes[row, col].set_xscale("log")
            axes[row, col].set_yscale("log")
            axes[row, col].set_title(f"{checkpoint} | w={weight:g}")
            axes[row, col].set_xlabel("conditional PC rank")
            axes[row, col].grid(alpha=0.2, which="both")
    axes[0, 0].set_ylabel("101-PC rolling median KL")
    axes[1, 0].set_ylabel("101-PC rolling median KL")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Gaussian KL decomposition across conditional PC rank")
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_correct_incorrect(agreement: pd.DataFrame, out: Path) -> None:
    metrics = (
        ("median_abs_empirical_std_change_macro", "|empirical std change|"),
        ("median_kl_symmetric_bias_corrected_macro", "bias-corrected symmetric KL"),
        ("median_abs_variance_z_macro", "|variance z|"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row, checkpoint in enumerate(("sigma_low", "final")):
        for col, (metric, label) in enumerate(metrics):
            ax = axes[row, col]
            selected = agreement[
                (agreement.checkpoint == checkpoint)
                & (agreement.stored_weight.isin(SELECTED_WEIGHTS))
            ]
            x = np.arange(len(SELECTED_WEIGHTS))
            width = 0.34
            for offset, category in ((-width / 2, "incorrect"), (width / 2, "correct")):
                group = (
                    selected[selected["bin"] == category]
                    .set_index("stored_weight")
                    .reindex(SELECTED_WEIGHTS)
                )
                ax.bar(x + offset, group[metric], width=width, label=category)
            ax.set_xticks(x, labels=[f"w={weight:g}" for weight in SELECTED_WEIGHTS])
            ax.set_yscale("log")
            ax.set_title(f"{checkpoint} | {label}")
            ax.grid(alpha=0.2, axis="y")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Effect magnitude in direction-correct and direction-incorrect PCs")
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    tables = args.input_root / "tables"
    figures = args.input_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rank = pd.read_csv(tables / "all_pc_rank_summary.csv.gz")
    effect_bins = pd.read_csv(tables / "effect_bin_summary.csv")
    snr_bins = pd.read_csv(tables / "snr_bin_summary.csv")
    rank_bins = pd.read_csv(tables / "rank_bin_summary.csv")
    agreement = pd.read_csv(tables / "agreement_bin_summary.csv")

    plot_all_pc_relative_change(rank, figures / "all_pcwise_relative_change.png")
    plot_top10_relative_change(rank, figures / "top10_pcwise_relative_change.png")
    plot_effect_vs_noise(rank, figures / "pcwise_effect_vs_noise_floor.png")
    plot_bin_accuracy(
        effect_bins,
        ["<0.5%", "0.5-1%", "1-2%", "2-5%", ">=5%"],
        "Direction accuracy versus predicted standard-deviation effect",
        "predicted |std change| bin",
        figures / "direction_accuracy_by_effect_size.png",
    )
    plot_bin_accuracy(
        snr_bins,
        ["|z|<1", "1<=|z|<2", "|z|>=2"],
        "Direction accuracy versus empirical variance signal-to-noise ratio",
        "empirical variance SNR bin",
        figures / "direction_accuracy_by_snr.png",
    )
    plot_resolved_by_rank(rank_bins, figures / "resolved_fraction_by_pc_rank.png")
    plot_kl_components(rank, figures / "kl_components_by_pc_rank.png")
    plot_correct_incorrect(
        agreement, figures / "correct_vs_incorrect_effect_distribution.png"
    )


if __name__ == "__main__":
    main()
