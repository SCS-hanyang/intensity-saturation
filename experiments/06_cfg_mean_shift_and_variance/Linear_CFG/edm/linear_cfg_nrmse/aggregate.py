#!/usr/bin/env python3
"""Aggregate and plot paired eigenmode NRMSE results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linear_cfg_nrmse/aggregate.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
EXPECTED_WEIGHTS = np.asarray([2.0, 2.5, 3.0, 3.5, 5.0])
EXPECTED_CLASSES = 47
EXPECTED_COMPONENTS = 100


def load_records(results_root: Path) -> list[dict[str, np.ndarray]]:
    records: list[dict[str, np.ndarray]] = []
    for path in sorted((results_root / "per_class").glob("class_*.npz")):
        with np.load(path) as source:
            record = {key: source[key] for key in source.files}
        if int(record["schema_version"]) != 1:
            raise ValueError(f"unsupported schema in {path}")
        if not np.array_equal(record["weights"], EXPECTED_WEIGHTS):
            raise ValueError(f"weight mismatch in {path}")
        if record["nrmse_heun"].shape != (len(EXPECTED_WEIGHTS), EXPECTED_COMPONENTS):
            raise ValueError(f"metric shape mismatch in {path}")
        records.append(record)
    if len(records) != EXPECTED_CLASSES:
        raise ValueError(f"expected {EXPECTED_CLASSES} classes and found {len(records)}")
    class_ids = [int(record["class_idx"]) for record in records]
    if len(set(class_ids)) != len(class_ids):
        raise ValueError("duplicate class results")
    return records


def stats(array: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "mean": array.mean(axis=0),
        "median": np.median(array, axis=0),
        "q10": np.quantile(array, 0.10, axis=0),
        "q90": np.quantile(array, 0.90, axis=0),
        "min": array.min(axis=0),
        "max": array.max(axis=0),
    }


def write_per_class_csv(
    path: Path,
    records: list[dict[str, np.ndarray]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "class_id",
                "stored_weight",
                "formula_gamma",
                "pc_rank",
                "nrmse_heun",
                "nrmse_equation",
                "equation_minus_heun",
                "nrmse_equation_vs_heun",
            ]
        )
        for record in records:
            class_id = int(record["class_idx"])
            for weight_index, weight in enumerate(record["weights"]):
                for rank_index in range(EXPECTED_COMPONENTS):
                    heun = float(record["nrmse_heun"][weight_index, rank_index])
                    equation = float(record["nrmse_equation"][weight_index, rank_index])
                    writer.writerow(
                        [
                            class_id,
                            f"{weight:g}",
                            f"{weight - 1:g}",
                            rank_index + 1,
                            f"{heun:.9g}",
                            f"{equation:.9g}",
                            f"{equation - heun:.9g}",
                            f"{record['nrmse_predictor_gap'][weight_index, rank_index]:.9g}",
                        ]
                    )


def write_aggregate_csv(
    path: Path,
    pooled_heun: np.ndarray,
    pooled_equation: np.ndarray,
    pooled_gap: np.ndarray,
    heun_stats: dict[str, np.ndarray],
    equation_stats: dict[str, np.ndarray],
    delta_stats: dict[str, np.ndarray],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "stored_weight",
                "formula_gamma",
                "pc_rank",
                "pooled_nrmse_heun",
                "pooled_nrmse_equation",
                "pooled_equation_minus_heun",
                "pooled_nrmse_equation_vs_heun",
                "class_mean_heun",
                "class_median_heun",
                "class_q10_heun",
                "class_q90_heun",
                "class_mean_equation",
                "class_median_equation",
                "class_q10_equation",
                "class_q90_equation",
                "class_mean_equation_minus_heun",
                "class_median_equation_minus_heun",
                "class_q10_equation_minus_heun",
                "class_q90_equation_minus_heun",
            ]
        )
        for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
            for rank_index in range(EXPECTED_COMPONENTS):
                writer.writerow(
                    [
                        f"{weight:g}",
                        f"{weight - 1:g}",
                        rank_index + 1,
                        f"{pooled_heun[weight_index, rank_index]:.9g}",
                        f"{pooled_equation[weight_index, rank_index]:.9g}",
                        f"{pooled_equation[weight_index, rank_index] - pooled_heun[weight_index, rank_index]:.9g}",
                        f"{pooled_gap[weight_index, rank_index]:.9g}",
                        f"{heun_stats['mean'][weight_index, rank_index]:.9g}",
                        f"{heun_stats['median'][weight_index, rank_index]:.9g}",
                        f"{heun_stats['q10'][weight_index, rank_index]:.9g}",
                        f"{heun_stats['q90'][weight_index, rank_index]:.9g}",
                        f"{equation_stats['mean'][weight_index, rank_index]:.9g}",
                        f"{equation_stats['median'][weight_index, rank_index]:.9g}",
                        f"{equation_stats['q10'][weight_index, rank_index]:.9g}",
                        f"{equation_stats['q90'][weight_index, rank_index]:.9g}",
                        f"{delta_stats['mean'][weight_index, rank_index]:.9g}",
                        f"{delta_stats['median'][weight_index, rank_index]:.9g}",
                        f"{delta_stats['q10'][weight_index, rank_index]:.9g}",
                        f"{delta_stats['q90'][weight_index, rank_index]:.9g}",
                    ]
                )


def write_top25_class_stats_csv(
    path: Path,
    heun_stats: dict[str, np.ndarray],
    equation_stats: dict[str, np.ndarray],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "stored_weight",
                "formula_gamma",
                "pc_rank",
                "class_mean_heun",
                "class_q10_heun",
                "class_q90_heun",
                "class_mean_equation",
                "class_q10_equation",
                "class_q90_equation",
            ]
        )
        for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
            for rank_index in range(25):
                writer.writerow(
                    [
                        f"{weight:g}",
                        f"{weight - 1:g}",
                        rank_index + 1,
                        f"{heun_stats['mean'][weight_index, rank_index]:.9g}",
                        f"{heun_stats['q10'][weight_index, rank_index]:.9g}",
                        f"{heun_stats['q90'][weight_index, rank_index]:.9g}",
                        f"{equation_stats['mean'][weight_index, rank_index]:.9g}",
                        f"{equation_stats['q10'][weight_index, rank_index]:.9g}",
                        f"{equation_stats['q90'][weight_index, rank_index]:.9g}",
                    ]
                )


def log_lambda_bin_stats(
    class_lambda: np.ndarray,
    class_values: np.ndarray,
    top: int = 25,
    num_bins: int = 20,
) -> dict[str, np.ndarray]:
    lambda_flat = class_lambda[:, :top].reshape(-1)
    if np.any(lambda_flat <= 0):
        raise ValueError("conditional eigenvalues must be positive for a log axis")
    value_flat = class_values[:, :, :top].transpose(0, 2, 1).reshape(
        -1, len(EXPECTED_WEIGHTS)
    )
    log_lambda = np.log(lambda_flat)
    edges = np.quantile(log_lambda, np.linspace(0.0, 1.0, num_bins + 1))
    if np.any(np.diff(edges) <= 0):
        raise ValueError("log-eigenvalue bin edges must be strictly increasing")
    bin_index = np.searchsorted(edges[1:-1], log_lambda, side="right")

    centers = np.empty(num_bins, dtype=np.float64)
    counts = np.empty(num_bins, dtype=np.int64)
    mean = np.empty((len(EXPECTED_WEIGHTS), num_bins), dtype=np.float64)
    q10 = np.empty_like(mean)
    q90 = np.empty_like(mean)
    for index in range(num_bins):
        selected = bin_index == index
        counts[index] = selected.sum()
        centers[index] = np.exp(log_lambda[selected].mean())
        bin_values = value_flat[selected]
        mean[:, index] = bin_values.mean(axis=0)
        q10[:, index], q90[:, index] = np.quantile(
            bin_values, [0.10, 0.90], axis=0
        )
    return {
        "center": centers,
        "lower": np.exp(edges[:-1]),
        "upper": np.exp(edges[1:]),
        "count": counts,
        "mean": mean,
        "q10": q10,
        "q90": q90,
    }


def write_top25_log_lambda_stats_csv(
    path: Path,
    heun_bins: dict[str, np.ndarray],
    equation_bins: dict[str, np.ndarray],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "stored_weight",
                "formula_gamma",
                "lambda_bin",
                "lambda_geometric_center",
                "lambda_lower",
                "lambda_upper",
                "class_rank_count",
                "mean_heun",
                "q10_heun",
                "q90_heun",
                "mean_equation",
                "q10_equation",
                "q90_equation",
            ]
        )
        for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
            for bin_index in range(len(heun_bins["center"])):
                writer.writerow(
                    [
                        f"{weight:g}",
                        f"{weight - 1:g}",
                        bin_index + 1,
                        f"{heun_bins['center'][bin_index]:.9g}",
                        f"{heun_bins['lower'][bin_index]:.9g}",
                        f"{heun_bins['upper'][bin_index]:.9g}",
                        int(heun_bins["count"][bin_index]),
                        f"{heun_bins['mean'][weight_index, bin_index]:.9g}",
                        f"{heun_bins['q10'][weight_index, bin_index]:.9g}",
                        f"{heun_bins['q90'][weight_index, bin_index]:.9g}",
                        f"{equation_bins['mean'][weight_index, bin_index]:.9g}",
                        f"{equation_bins['q10'][weight_index, bin_index]:.9g}",
                        f"{equation_bins['q90'][weight_index, bin_index]:.9g}",
                    ]
                )


def make_comparison_figure(
    path: Path,
    pooled_heun: np.ndarray,
    pooled_equation: np.ndarray,
    class_heun: np.ndarray,
    class_equation: np.ndarray,
) -> None:
    ranks = np.arange(1, EXPECTED_COMPONENTS + 1)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    heun_q10, heun_q90 = np.quantile(class_heun, [0.10, 0.90], axis=0)
    equation_q10, equation_q90 = np.quantile(class_equation, [0.10, 0.90], axis=0)

    for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
        axis = axes_flat[weight_index]
        axis.fill_between(
            ranks,
            heun_q10[weight_index],
            heun_q90[weight_index],
            color="#4C78A8",
            alpha=0.13,
        )
        axis.fill_between(
            ranks,
            equation_q10[weight_index],
            equation_q90[weight_index],
            color="#E45756",
            alpha=0.13,
        )
        axis.plot(
            ranks,
            pooled_heun[weight_index],
            color="#1F4E79",
            linewidth=1.9,
            label="Full linear-CFG Heun",
        )
        axis.plot(
            ranks,
            pooled_equation[weight_index],
            color="#C43C39",
            linewidth=1.9,
            label="CPC equation",
        )
        axis.set_title(rf"stored $w={weight:g}$, paper $\gamma={weight - 1:g}$")
        axis.set_yscale("log")
        axis.grid(alpha=0.22)
        axis.set_xlim(1, EXPECTED_COMPONENTS)

    for row in range(2):
        axes[row, 0].set_ylabel("NRMSE vs. nonlinear CFG sample\n(log scale)")
    for col in range(3):
        axes[1, col].set_xlabel("Conditional eigenvector rank")
    axes_flat[5].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[5].legend(handles, labels, frameon=False, loc="center", fontsize=12)
    axes_flat[5].text(
        0.5,
        0.34,
        "Solid: sample-pooled NRMSE\nShading: class 10th-90th percentile",
        ha="center",
        va="center",
        transform=axes_flat[5].transAxes,
    )
    fig.suptitle(
        "Eigenmode prediction error: numerical linear-CFG Heun vs. CPC trajectory equation",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def make_top25_class_mean_figure(
    path: Path,
    class_heun: np.ndarray,
    class_equation: np.ndarray,
) -> None:
    ranks = np.arange(1, 26)
    heun_mean = class_heun[:, :, :25].mean(axis=0)
    equation_mean = class_equation[:, :, :25].mean(axis=0)
    heun_q10, heun_q90 = np.quantile(
        class_heun[:, :, :25], [0.10, 0.90], axis=0
    )
    equation_q10, equation_q90 = np.quantile(
        class_equation[:, :, :25], [0.10, 0.90], axis=0
    )

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
        axis = axes_flat[weight_index]
        axis.fill_between(
            ranks,
            heun_q10[weight_index],
            heun_q90[weight_index],
            color="#4C78A8",
            alpha=0.16,
        )
        axis.fill_between(
            ranks,
            equation_q10[weight_index],
            equation_q90[weight_index],
            color="#E45756",
            alpha=0.16,
        )
        axis.plot(
            ranks,
            heun_mean[weight_index],
            color="#1F4E79",
            linewidth=2.0,
            label="Full linear-CFG Heun",
        )
        axis.plot(
            ranks,
            equation_mean[weight_index],
            color="#C43C39",
            linewidth=2.0,
            label="CPC equation",
        )
        axis.set_title(rf"stored $w={weight:g}$, paper $\gamma={weight - 1:g}$")
        axis.set_yscale("log")
        axis.grid(alpha=0.22)
        axis.set_xlim(1, 25)
        axis.set_xticks([1, 5, 10, 15, 20, 25])

    for row in range(2):
        axes[row, 0].set_ylabel("NRMSE vs. nonlinear CFG sample\n(log scale)")
    for col in range(3):
        axes[1, col].set_xlabel("Conditional eigenvector rank")
    axes_flat[5].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[5].legend(handles, labels, frameon=False, loc="center", fontsize=12)
    axes_flat[5].text(
        0.5,
        0.34,
        "Solid: arithmetic mean across 47 classes\n"
        "Shading: class 10th-90th percentile",
        ha="center",
        va="center",
        transform=axes_flat[5].transAxes,
    )
    fig.suptitle(
        "Top-25 eigenmode NRMSE: class mean and 10th-90th percentile",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def make_top25_linear_rank_figure(
    path: Path,
    class_heun: np.ndarray,
    class_equation: np.ndarray,
    y_max: float,
) -> None:
    ranks = np.arange(1, 26)
    heun_mean = class_heun[:, :, :25].mean(axis=0)
    equation_mean = class_equation[:, :, :25].mean(axis=0)
    heun_q10, heun_q90 = np.quantile(
        class_heun[:, :, :25], [0.10, 0.90], axis=0
    )
    equation_q10, equation_q90 = np.quantile(
        class_equation[:, :, :25], [0.10, 0.90], axis=0
    )

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
        axis = axes_flat[weight_index]
        axis.fill_between(
            ranks,
            heun_q10[weight_index],
            heun_q90[weight_index],
            color="#4C78A8",
            alpha=0.16,
        )
        axis.fill_between(
            ranks,
            equation_q10[weight_index],
            equation_q90[weight_index],
            color="#E45756",
            alpha=0.16,
        )
        axis.plot(
            ranks,
            heun_mean[weight_index],
            color="#1F4E79",
            linewidth=2.0,
            label="Full linear-CFG Heun",
        )
        axis.plot(
            ranks,
            equation_mean[weight_index],
            color="#C43C39",
            linewidth=2.0,
            label="CPC equation",
        )
        axis.set_title(rf"stored $w={weight:g}$, paper $\gamma={weight - 1:g}$")
        axis.grid(alpha=0.22)
        axis.set_xlim(1, 25)
        axis.set_ylim(0.0, y_max)
        axis.set_xticks([1, 5, 10, 15, 20, 25])

    for row in range(2):
        axes[row, 0].set_ylabel("NRMSE vs. nonlinear CFG sample\n(linear scale)")
    for col in range(3):
        axes[1, col].set_xlabel("Conditional eigenvector rank")
    axes_flat[5].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[5].legend(handles, labels, frameon=False, loc="center", fontsize=12)
    axes_flat[5].text(
        0.5,
        0.31,
        "Solid: arithmetic mean across 47 classes\n"
        "Shading: class 10th-90th percentile\n"
        f"Linear y-range: [0, {y_max:.2f}], calibrated to w=2.5\n"
        "Higher values are clipped",
        ha="center",
        va="center",
        transform=axes_flat[5].transAxes,
    )
    fig.suptitle(
        "Top-25 eigenmode NRMSE with a w=2.5-calibrated linear y-axis",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def make_top25_linear_log_lambda_figure(
    path: Path,
    heun_bins: dict[str, np.ndarray],
    equation_bins: dict[str, np.ndarray],
    y_max: float,
) -> None:
    centers = heun_bins["center"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
        axis = axes_flat[weight_index]
        axis.fill_between(
            centers,
            heun_bins["q10"][weight_index],
            heun_bins["q90"][weight_index],
            color="#4C78A8",
            alpha=0.16,
        )
        axis.fill_between(
            centers,
            equation_bins["q10"][weight_index],
            equation_bins["q90"][weight_index],
            color="#E45756",
            alpha=0.16,
        )
        axis.plot(
            centers,
            heun_bins["mean"][weight_index],
            color="#1F4E79",
            linewidth=2.0,
            marker="o",
            markersize=3.2,
            label="Full linear-CFG Heun",
        )
        axis.plot(
            centers,
            equation_bins["mean"][weight_index],
            color="#C43C39",
            linewidth=2.0,
            marker="o",
            markersize=3.2,
            label="CPC equation",
        )
        axis.set_title(rf"stored $w={weight:g}$, paper $\gamma={weight - 1:g}$")
        axis.set_xscale("log")
        axis.set_xlim(centers.max() * 1.06, centers.min() / 1.06)
        axis.set_ylim(0.0, y_max)
        axis.grid(alpha=0.22)

    for row in range(2):
        axes[row, 0].set_ylabel("NRMSE vs. nonlinear CFG sample\n(linear scale)")
    for col in range(3):
        axes[1, col].set_xlabel(
            r"Conditional eigenvalue $\lambda_{c,i}$ (log scale, descending)"
        )
    axes_flat[5].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[5].legend(handles, labels, frameon=False, loc="center", fontsize=12)
    axes_flat[5].text(
        0.5,
        0.28,
        "PC 1-25 class-rank pairs grouped into\n"
        "20 equal-count log-eigenvalue bins\n"
        "Solid: bin mean; shading: bin 10th-90th percentile\n"
        f"Linear y-range: [0, {y_max:.2f}], calibrated to w=2.5\n"
        "Higher values are clipped",
        ha="center",
        va="center",
        transform=axes_flat[5].transAxes,
    )
    fig.suptitle(
        "Top-25 eigenmode NRMSE over conditional eigenvalue",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def make_difference_figure(
    path: Path,
    pooled_heun: np.ndarray,
    pooled_equation: np.ndarray,
    pooled_gap: np.ndarray,
    class_heun: np.ndarray,
    class_equation: np.ndarray,
    class_gap: np.ndarray,
) -> None:
    ranks = np.arange(1, EXPECTED_COMPONENTS + 1)
    pooled_delta = pooled_equation - pooled_heun
    class_delta = class_equation - class_heun
    delta_q10, delta_q90 = np.quantile(class_delta, [0.10, 0.90], axis=0)
    gap_q10, gap_q90 = np.quantile(class_gap, [0.10, 0.90], axis=0)
    colors = plt.cm.viridis(np.linspace(0.08, 0.90, len(EXPECTED_WEIGHTS)))

    fig, axes = plt.subplots(
        2,
        5,
        figsize=(20, 8),
        sharex=True,
        constrained_layout=True,
    )
    for weight_index, (weight, color) in enumerate(zip(EXPECTED_WEIGHTS, colors)):
        gap_axis = axes[0, weight_index]
        delta_axis = axes[1, weight_index]
        gap_axis.fill_between(
            ranks,
            gap_q10[weight_index],
            gap_q90[weight_index],
            color=color,
            alpha=0.14,
        )
        gap_axis.plot(
            ranks,
            pooled_gap[weight_index],
            color=color,
            linewidth=1.8,
        )
        gap_axis.set_yscale("log")
        gap_axis.set_title(rf"$w={weight:g}$, $\gamma={weight - 1:g}$")
        gap_axis.grid(alpha=0.22)
        gap_axis.set_xlim(1, EXPECTED_COMPONENTS)

        delta_axis.fill_between(
            ranks,
            delta_q10[weight_index],
            delta_q90[weight_index],
            color=color,
            alpha=0.14,
        )
        delta_axis.plot(
            ranks,
            pooled_delta[weight_index],
            color=color,
            linewidth=1.8,
        )
        delta_axis.axhline(0.0, color="black", linewidth=0.9)
        delta_axis.grid(alpha=0.22)
        delta_axis.set_xlim(1, EXPECTED_COMPONENTS)
        delta_axis.set_xlabel("Eigenvector rank")

    axes[0, 0].set_ylabel("Heun vs. equation NRMSE\n(log scale)")
    axes[1, 0].set_ylabel(r"$\mathrm{NRMSE}_{equation}-\mathrm{NRMSE}_{Heun}$")
    fig.suptitle(
        "Difference between the linear-CFG Heun and CPC-equation predictors\n"
        "Solid: sample-pooled metric; shading: class 10th-90th percentile",
        fontsize=15,
    )
    fig.savefig(path, dpi=220)
    plt.close(fig)


def band_pooled_nrmse(
    squared_errors: np.ndarray, target_energy: np.ndarray, start: int, stop: int
) -> np.ndarray:
    return np.sqrt(
        squared_errors[:, :, start:stop].sum(axis=(0, 2))
        / target_energy[:, :, start:stop].sum(axis=(0, 2))
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()
    results_root = args.results_root.resolve()
    records = load_records(results_root)

    squared_error_heun = np.stack([r["squared_error_heun"] for r in records])
    squared_error_equation = np.stack([r["squared_error_equation"] for r in records])
    squared_gap = np.stack([r["squared_gap"] for r in records])
    target_energy = np.stack([r["target_energy"] for r in records])
    class_heun = np.stack([r["nrmse_heun"] for r in records])
    class_equation = np.stack([r["nrmse_equation"] for r in records])
    class_gap = np.stack([r["nrmse_predictor_gap"] for r in records])
    class_lambda = np.stack([r["lambda_c"] for r in records])

    pooled_heun = np.sqrt(squared_error_heun.sum(axis=0) / target_energy.sum(axis=0))
    pooled_equation = np.sqrt(
        squared_error_equation.sum(axis=0) / target_energy.sum(axis=0)
    )
    pooled_gap = np.sqrt(squared_gap.sum(axis=0) / target_energy.sum(axis=0))
    heun_stats = stats(class_heun)
    equation_stats = stats(class_equation)
    delta_stats = stats(class_equation - class_heun)
    heun_lambda_bins = log_lambda_bin_stats(class_lambda, class_heun)
    equation_lambda_bins = log_lambda_bin_stats(class_lambda, class_equation)
    reference_weight_index = int(np.flatnonzero(EXPECTED_WEIGHTS == 2.5)[0])
    y_reference_values = np.concatenate(
        [
            heun_stats[key][reference_weight_index, :25]
            for key in ("mean", "q10", "q90")
        ]
        + [
            equation_stats[key][reference_weight_index, :25]
            for key in ("mean", "q10", "q90")
        ]
        + [
            heun_lambda_bins[key][reference_weight_index]
            for key in ("mean", "q10", "q90")
        ]
        + [
            equation_lambda_bins[key][reference_weight_index]
            for key in ("mean", "q10", "q90")
        ]
    )
    linear_y_max = float(y_reference_values.max() * 1.04)

    tables = results_root / "tables"
    figures = results_root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    write_per_class_csv(tables / "per_class_rank_nrmse.csv", records)
    write_aggregate_csv(
        tables / "aggregate_rank_nrmse.csv",
        pooled_heun,
        pooled_equation,
        pooled_gap,
        heun_stats,
        equation_stats,
        delta_stats,
    )
    write_top25_class_stats_csv(
        tables / "top25_class_mean_q10_q90.csv",
        heun_stats,
        equation_stats,
    )
    write_top25_log_lambda_stats_csv(
        tables / "top25_log_lambda_binned_mean_q10_q90.csv",
        heun_lambda_bins,
        equation_lambda_bins,
    )
    make_comparison_figure(
        figures / "nrmse_comparison_top100.png",
        pooled_heun,
        pooled_equation,
        class_heun,
        class_equation,
    )
    make_difference_figure(
        figures / "nrmse_difference_top100.png",
        pooled_heun,
        pooled_equation,
        pooled_gap,
        class_heun,
        class_equation,
        class_gap,
    )
    make_top25_class_mean_figure(
        figures / "nrmse_class_mean_q10_q90_top25.png",
        class_heun,
        class_equation,
    )
    make_top25_linear_rank_figure(
        figures / "nrmse_class_mean_q10_q90_top25_linear_rank.png",
        class_heun,
        class_equation,
        linear_y_max,
    )
    make_top25_linear_log_lambda_figure(
        figures / "nrmse_log_lambda_binned_mean_q10_q90_top25_linear.png",
        heun_lambda_bins,
        equation_lambda_bins,
        linear_y_max,
    )
    np.savez_compressed(
        results_root / "aggregate.npz",
        class_ids=np.asarray([int(r["class_idx"]) for r in records]),
        weights=EXPECTED_WEIGHTS,
        formula_gamma=EXPECTED_WEIGHTS - 1.0,
        ranks=np.arange(1, EXPECTED_COMPONENTS + 1),
        pooled_nrmse_heun=pooled_heun,
        pooled_nrmse_equation=pooled_equation,
        pooled_nrmse_predictor_gap=pooled_gap,
        class_nrmse_heun=class_heun,
        class_nrmse_equation=class_equation,
        class_nrmse_predictor_gap=class_gap,
        class_lambda_c=class_lambda,
        linear_y_max_w2_5=linear_y_max,
    )

    bands = ((1, 10), (11, 50), (51, 100), (1, 100))
    summary_rows = []
    for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
        for start_rank, stop_rank in bands:
            start, stop = start_rank - 1, stop_rank
            heun = band_pooled_nrmse(
                squared_error_heun[:, weight_index : weight_index + 1],
                target_energy[:, weight_index : weight_index + 1],
                start,
                stop,
            )[0]
            equation = band_pooled_nrmse(
                squared_error_equation[:, weight_index : weight_index + 1],
                target_energy[:, weight_index : weight_index + 1],
                start,
                stop,
            )[0]
            gap = band_pooled_nrmse(
                squared_gap[:, weight_index : weight_index + 1],
                target_energy[:, weight_index : weight_index + 1],
                start,
                stop,
            )[0]
            summary_rows.append(
                {
                    "stored_weight": float(weight),
                    "formula_gamma": float(weight - 1.0),
                    "rank_band": f"{start_rank}-{stop_rank}",
                    "pooled_nrmse_heun": float(heun),
                    "pooled_nrmse_equation": float(equation),
                    "equation_minus_heun": float(equation - heun),
                    "pooled_nrmse_equation_vs_heun": float(gap),
                }
            )
    with (tables / "summary_by_weight_and_band.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (results_root / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "classes": EXPECTED_CLASSES,
                "samples_per_class_weight": int(records[0]["n_samples"]),
                "weights": EXPECTED_WEIGHTS.tolist(),
                "formula_gamma": (EXPECTED_WEIGHTS - 1.0).tolist(),
                "components": EXPECTED_COMPONENTS,
                "bands": summary_rows,
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    print(json.dumps(summary_rows, indent=2))
    print(f"outputs={results_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
