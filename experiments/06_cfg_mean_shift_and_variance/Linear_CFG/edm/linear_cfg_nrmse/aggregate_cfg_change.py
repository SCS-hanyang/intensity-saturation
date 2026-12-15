#!/usr/bin/env python3
"""Aggregate eigenmode NRMSE for CFG-induced coefficient changes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aggregate import log_lambda_bin_stats, stats


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linear_cfg_nrmse/aggregate_cfg_change.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results_cfg_change"
EXPECTED_WEIGHTS = np.asarray([2.0, 2.5, 3.0, 3.5, 5.0])
EXPECTED_CLASSES = 47
EXPECTED_COMPONENTS = 100
TOP = 25


def load_records(results_root: Path) -> list[dict[str, np.ndarray]]:
    records: list[dict[str, np.ndarray]] = []
    for path in sorted((results_root / "per_class").glob("class_*.npz")):
        with np.load(path) as source:
            record = {key: source[key] for key in source.files}
        if int(record["schema_version"]) != 1:
            raise ValueError(f"unsupported schema in {path}")
        if float(record["baseline_weight"]) != 1.0:
            raise ValueError(f"baseline mismatch in {path}")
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


def write_rank_csv(
    path: Path,
    class_ids: np.ndarray,
    class_heun: np.ndarray,
    class_equation: np.ndarray,
    pooled_heun: np.ndarray,
    pooled_equation: np.ndarray,
) -> None:
    heun_stats = stats(class_heun)
    equation_stats = stats(class_equation)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "stored_weight",
                "formula_gamma",
                "pc_rank",
                "pooled_change_nrmse_heun",
                "pooled_change_nrmse_equation",
                "class_mean_change_nrmse_heun",
                "class_q10_change_nrmse_heun",
                "class_q90_change_nrmse_heun",
                "class_mean_change_nrmse_equation",
                "class_q10_change_nrmse_equation",
                "class_q90_change_nrmse_equation",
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
                        f"{heun_stats['mean'][weight_index, rank_index]:.9g}",
                        f"{heun_stats['q10'][weight_index, rank_index]:.9g}",
                        f"{heun_stats['q90'][weight_index, rank_index]:.9g}",
                        f"{equation_stats['mean'][weight_index, rank_index]:.9g}",
                        f"{equation_stats['q10'][weight_index, rank_index]:.9g}",
                        f"{equation_stats['q90'][weight_index, rank_index]:.9g}",
                    ]
                )

    per_class_path = path.with_name("per_class_rank_cfg_change_nrmse.csv")
    with per_class_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "class_id",
                "stored_weight",
                "formula_gamma",
                "pc_rank",
                "change_nrmse_heun",
                "change_nrmse_equation",
            ]
        )
        for class_index, class_id in enumerate(class_ids):
            for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
                for rank_index in range(EXPECTED_COMPONENTS):
                    writer.writerow(
                        [
                            int(class_id),
                            f"{weight:g}",
                            f"{weight - 1:g}",
                            rank_index + 1,
                            f"{class_heun[class_index, weight_index, rank_index]:.9g}",
                            f"{class_equation[class_index, weight_index, rank_index]:.9g}",
                        ]
                    )


def write_lambda_csv(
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
                "mean_change_nrmse_heun",
                "q10_change_nrmse_heun",
                "q90_change_nrmse_heun",
                "mean_change_nrmse_equation",
                "q10_change_nrmse_equation",
                "q90_change_nrmse_equation",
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


def draw_panel(
    axis: plt.Axes,
    x: np.ndarray,
    weight_index: int,
    heun_mean: np.ndarray,
    heun_q10: np.ndarray,
    heun_q90: np.ndarray,
    equation_mean: np.ndarray,
    equation_q10: np.ndarray,
    equation_q90: np.ndarray,
    markers: bool,
) -> None:
    axis.fill_between(
        x, heun_q10[weight_index], heun_q90[weight_index], color="#4C78A8", alpha=0.16
    )
    axis.fill_between(
        x,
        equation_q10[weight_index],
        equation_q90[weight_index],
        color="#E45756",
        alpha=0.16,
    )
    marker = "o" if markers else None
    axis.plot(
        x,
        heun_mean[weight_index],
        color="#1F4E79",
        linewidth=2.0,
        marker=marker,
        markersize=3.2,
        label="Full linear-CFG Heun change",
    )
    axis.plot(
        x,
        equation_mean[weight_index],
        color="#C43C39",
        linewidth=2.0,
        marker=marker,
        markersize=3.2,
        label="CPC-equation change",
    )
    axis.grid(alpha=0.22)


def make_rank_figure(
    path: Path,
    class_heun: np.ndarray,
    class_equation: np.ndarray,
    y_max: float,
) -> None:
    ranks = np.arange(1, TOP + 1)
    heun_mean = class_heun[:, :, :TOP].mean(axis=0)
    equation_mean = class_equation[:, :, :TOP].mean(axis=0)
    heun_q10, heun_q90 = np.quantile(class_heun[:, :, :TOP], [0.10, 0.90], axis=0)
    equation_q10, equation_q90 = np.quantile(
        class_equation[:, :, :TOP], [0.10, 0.90], axis=0
    )

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
        axis = axes_flat[weight_index]
        draw_panel(
            axis,
            ranks,
            weight_index,
            heun_mean,
            heun_q10,
            heun_q90,
            equation_mean,
            equation_q10,
            equation_q90,
            markers=False,
        )
        axis.set_title(rf"$w=1\rightarrow {weight:g}$, paper $\gamma={weight - 1:g}$")
        axis.set_xlim(1, TOP)
        axis.set_ylim(0.0, y_max)
        axis.set_xticks([1, 5, 10, 15, 20, 25])

    for row in range(2):
        axes[row, 0].set_ylabel("NRMSE of predicted CFG change\n(linear scale)")
    for col in range(3):
        axes[1, col].set_xlabel("Conditional eigenvector rank")
    axes_flat[5].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[5].legend(handles, labels, frameon=False, loc="center", fontsize=11)
    axes_flat[5].text(
        0.5,
        0.29,
        "Solid: arithmetic mean across 47 classes\n"
        "Shading: class 10th-90th percentile\n"
        f"Linear y-range: [0, {y_max:.2f}], calibrated to w=2.5\n"
        "Higher values are clipped",
        ha="center",
        va="center",
        transform=axes_flat[5].transAxes,
    )
    fig.suptitle(
        r"Accuracy of the predicted CFG-induced change "
        r"$u_{c,i}^{\top}(x_w-x_{w=1})$: PC 1-25",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def make_lambda_figure(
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
        draw_panel(
            axis,
            centers,
            weight_index,
            heun_bins["mean"],
            heun_bins["q10"],
            heun_bins["q90"],
            equation_bins["mean"],
            equation_bins["q10"],
            equation_bins["q90"],
            markers=True,
        )
        axis.set_title(rf"$w=1\rightarrow {weight:g}$, paper $\gamma={weight - 1:g}$")
        axis.set_xscale("log")
        axis.set_xlim(centers.max() * 1.06, centers.min() / 1.06)
        axis.set_ylim(0.0, y_max)

    for row in range(2):
        axes[row, 0].set_ylabel("NRMSE of predicted CFG change\n(linear scale)")
    for col in range(3):
        axes[1, col].set_xlabel(
            r"Conditional eigenvalue $\lambda_{c,i}$ (log scale, descending)"
        )
    axes_flat[5].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[5].legend(handles, labels, frameon=False, loc="center", fontsize=11)
    axes_flat[5].text(
        0.5,
        0.25,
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
        r"Accuracy of the predicted CFG-induced change over $\lambda_{c,i}$: PC 1-25",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()
    results_root = args.results_root.resolve()
    records = load_records(results_root)

    class_ids = np.asarray([int(record["class_idx"]) for record in records])
    class_heun = np.stack([record["nrmse_heun"] for record in records])
    class_equation = np.stack([record["nrmse_equation"] for record in records])
    class_gap = np.stack([record["nrmse_predictor_gap"] for record in records])
    class_lambda = np.stack([record["lambda_c"] for record in records])
    squared_error_heun = np.stack([record["squared_error_heun"] for record in records])
    squared_error_equation = np.stack(
        [record["squared_error_equation"] for record in records]
    )
    target_energy = np.stack([record["target_energy"] for record in records])
    pooled_heun = np.sqrt(squared_error_heun.sum(axis=0) / target_energy.sum(axis=0))
    pooled_equation = np.sqrt(
        squared_error_equation.sum(axis=0) / target_energy.sum(axis=0)
    )

    heun_stats = stats(class_heun)
    equation_stats = stats(class_equation)
    heun_bins = log_lambda_bin_stats(class_lambda, class_heun, top=TOP)
    equation_bins = log_lambda_bin_stats(class_lambda, class_equation, top=TOP)
    reference_index = int(np.flatnonzero(EXPECTED_WEIGHTS == 2.5)[0])
    y_reference = np.concatenate(
        [heun_stats[key][reference_index, :TOP] for key in ("mean", "q10", "q90")]
        + [
            equation_stats[key][reference_index, :TOP]
            for key in ("mean", "q10", "q90")
        ]
        + [heun_bins[key][reference_index] for key in ("mean", "q10", "q90")]
        + [equation_bins[key][reference_index] for key in ("mean", "q10", "q90")]
    )
    y_max = float(y_reference.max() * 1.04)

    tables = results_root / "tables"
    figures = results_root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    write_rank_csv(
        tables / "aggregate_rank_cfg_change_nrmse.csv",
        class_ids,
        class_heun,
        class_equation,
        pooled_heun,
        pooled_equation,
    )
    write_lambda_csv(
        tables / "top25_log_lambda_binned_cfg_change_nrmse.csv",
        heun_bins,
        equation_bins,
    )
    make_rank_figure(
        figures / "cfg_change_nrmse_top25_linear_rank.png",
        class_heun,
        class_equation,
        y_max,
    )
    make_lambda_figure(
        figures / "cfg_change_nrmse_top25_linear_log_lambda.png",
        heun_bins,
        equation_bins,
        y_max,
    )

    summary_rows: list[dict[str, float]] = []
    for weight_index, weight in enumerate(EXPECTED_WEIGHTS):
        heun_top25 = np.sqrt(
            squared_error_heun[:, weight_index, :TOP].sum()
            / target_energy[:, weight_index, :TOP].sum()
        )
        equation_top25 = np.sqrt(
            squared_error_equation[:, weight_index, :TOP].sum()
            / target_energy[:, weight_index, :TOP].sum()
        )
        summary_rows.append(
            {
                "stored_weight": float(weight),
                "formula_gamma": float(weight - 1.0),
                "pooled_top25_change_nrmse_heun": float(heun_top25),
                "pooled_top25_change_nrmse_equation": float(equation_top25),
            }
        )
    with (tables / "summary_top25_cfg_change_nrmse.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    np.savez_compressed(
        results_root / "aggregate.npz",
        class_ids=class_ids,
        baseline_weight=np.asarray(1.0),
        weights=EXPECTED_WEIGHTS,
        formula_gamma=EXPECTED_WEIGHTS - 1.0,
        ranks=np.arange(1, EXPECTED_COMPONENTS + 1),
        class_nrmse_heun=class_heun,
        class_nrmse_equation=class_equation,
        class_nrmse_predictor_gap=class_gap,
        class_lambda_c=class_lambda,
        pooled_nrmse_heun=pooled_heun,
        pooled_nrmse_equation=pooled_equation,
        linear_y_max_w2_5=y_max,
    )
    with (results_root / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "classes": EXPECTED_CLASSES,
                "samples_per_class_weight": int(records[0]["n_samples"]),
                "baseline_weight": 1.0,
                "weights": EXPECTED_WEIGHTS.tolist(),
                "components": EXPECTED_COMPONENTS,
                "figure_components": TOP,
                "linear_y_max_w2_5": y_max,
                "pooled_top25": summary_rows,
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    print(json.dumps(summary_rows, indent=2))
    print(f"linear_y_max_w2_5={y_max:.9g}")
    print(f"outputs={results_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
