#!/usr/bin/env python3
"""Top-PCA calibration against linear-Heun in actual-magnitude percentile bins.

For each class and mode, samples are binned by abs(a_i).  We report signed
calibration bias (positive means linear over-prediction), magnitude MAE, and
coefficient RMSE.  Errors use both the class-wide RMS (absolute scale) and the
within-bin actual magnitude (relative accuracy).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/analyze_quantile_calibration.py').parent
DEFAULT_TOP_K = 10
PERCENTILE_EDGES = (0, 50, 75, 90, 95, 99, 100)
REGIONS = ((0, 90), (90, 95), (95, 99), (99, 100))

CLR_ACTUAL = "#1f77b4"
CLR_PRED = "#d62728"
CLR_REF = "#444444"

METRICS = (
    "n_samples",
    "mean_actual_abs_over_rms",
    "mean_predicted_abs_over_rms",
    "predicted_to_actual_mean_abs_ratio",
    "signed_bias_over_rms",
    "signed_bias_pct",
    "magnitude_mae_over_rms",
    "magnitude_mae_pct",
    "coefficient_rmse_over_rms",
    "coefficient_nrmse_within_bin",
    "actual_larger_fraction",
    "sign_mismatch_fraction",
)


def percentile_masks(
    values: np.ndarray,
    intervals: Sequence[Tuple[int, int]],
) -> Iterable[Tuple[str, np.ndarray]]:
    """Make exact rank-based percentile subsets, avoiding tied cut boundaries."""
    order = np.argsort(values, kind="mergesort")
    size = values.size
    for lo, hi in intervals:
        start = int(round(lo / 100.0 * size))
        stop = int(round(hi / 100.0 * size))
        mask = np.zeros(size, dtype=bool)
        mask[order[start:stop]] = True
        yield f"{lo}-{hi}%", mask


def measure(
    actual: np.ndarray,
    predicted: np.ndarray,
    mask: np.ndarray,
    class_rms: float,
) -> Dict[str, float]:
    actual = actual[mask]
    predicted = predicted[mask]
    actual_abs = np.abs(actual)
    predicted_abs = np.abs(predicted)
    magnitude_residual = predicted_abs - actual_abs
    coefficient_residual = predicted - actual

    mean_actual = float(actual_abs.mean())
    mean_predicted = float(predicted_abs.mean())
    magnitude_mae = float(np.mean(np.abs(magnitude_residual)))
    coefficient_rmse = float(np.sqrt(np.mean(coefficient_residual**2)))
    bin_rms = float(np.sqrt(np.mean(actual**2)))
    scale = max(class_rms, 1e-30)

    return {
        "n_samples": int(mask.sum()),
        "mean_actual_abs_over_rms": mean_actual / scale,
        "mean_predicted_abs_over_rms": mean_predicted / scale,
        "predicted_to_actual_mean_abs_ratio": mean_predicted / max(mean_actual, 1e-30),
        "signed_bias_over_rms": float(magnitude_residual.mean() / scale),
        "signed_bias_pct": float(
            100.0 * magnitude_residual.mean() / max(mean_actual, 1e-30)
        ),
        "magnitude_mae_over_rms": magnitude_mae / scale,
        "magnitude_mae_pct": 100.0 * magnitude_mae / max(mean_actual, 1e-30),
        "coefficient_rmse_over_rms": coefficient_rmse / scale,
        "coefficient_nrmse_within_bin": coefficient_rmse / max(bin_rms, 1e-30),
        "actual_larger_fraction": float(np.mean(actual_abs > predicted_abs)),
        "sign_mismatch_fraction": float(
            np.mean(np.sign(actual) != np.sign(predicted))
        ),
    }


def collect(files: Sequence[Path], top_k: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    bin_rows: List[Dict[str, float]] = []
    region_rows: List[Dict[str, float]] = []
    bin_intervals = tuple(zip(PERCENTILE_EDGES[:-1], PERCENTILE_EDGES[1:]))

    for path in files:
        class_idx = int(path.name.split("_")[1])
        with np.load(path) as data:
            all_actual = data["coeff_gen"].astype(np.float64)
            all_predicted = data["coeff_pred"].astype(np.float64)
        if all_actual.shape[1] < top_k:
            raise ValueError(f"{path} contains only {all_actual.shape[1]} modes")

        for rank in range(1, top_k + 1):
            actual = all_actual[:, rank - 1]
            predicted = all_predicted[:, rank - 1]
            magnitude = np.abs(actual)
            class_rms = float(np.sqrt(np.mean(actual**2)))

            for label, mask in percentile_masks(magnitude, bin_intervals):
                bin_rows.append({
                    "class_idx": class_idx,
                    "rank": rank,
                    "bin_label": label,
                    **measure(actual, predicted, mask, class_rms),
                })
            for label, mask in percentile_masks(magnitude, REGIONS):
                region_rows.append({
                    "class_idx": class_idx,
                    "rank": rank,
                    "region": label,
                    **measure(actual, predicted, mask, class_rms),
                })
        print(f"[class {class_idx}] done", flush=True)

    return pd.DataFrame(bin_rows), pd.DataFrame(region_rows)


def aggregate(frame: pd.DataFrame, groups: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    for keys, group in frame.groupby(list(groups), sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: Dict[str, float] = dict(zip(groups, keys))
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(np.nanmean(values))
            row[f"{metric}_p10"] = float(np.nanpercentile(values, 10))
            row[f"{metric}_p90"] = float(np.nanpercentile(values, 90))
        rows.append(row)
    return pd.DataFrame(rows)


def bin_labels() -> List[str]:
    return [
        f"{lo}-{hi}%"
        for lo, hi in zip(PERCENTILE_EDGES[:-1], PERCENTILE_EDGES[1:])
    ]


def ordered(frame: pd.DataFrame, rank: int, labels: Sequence[str]) -> pd.DataFrame:
    subset = frame[frame["rank"] == rank].copy()
    subset["bin_label"] = pd.Categorical(subset["bin_label"], labels, ordered=True)
    return subset.sort_values("bin_label")


def matrix(frame: pd.DataFrame, top_k: int, metric: str) -> np.ndarray:
    labels = bin_labels()
    values = np.empty((top_k, len(labels)), dtype=np.float64)
    for rank in range(1, top_k + 1):
        values[rank - 1] = ordered(frame, rank, labels)[f"{metric}_mean"].to_numpy()
    return values


def finish(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {path}", flush=True)


def plot_calibration(frame: pd.DataFrame, figures: Path, top_k: int) -> None:
    labels = bin_labels()
    x = np.arange(len(labels))
    cols = 2
    rows = int(np.ceil(top_k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12.5, 3.25 * rows), squeeze=False)
    for rank in range(1, top_k + 1):
        ax = axes[(rank - 1) // cols, (rank - 1) % cols]
        subset = ordered(frame, rank, labels)
        for metric, color, name in (
            ("mean_actual_abs_over_rms", CLR_ACTUAL, "diffusion actual"),
            ("mean_predicted_abs_over_rms", CLR_PRED, "linear prediction"),
        ):
            mean = subset[f"{metric}_mean"].to_numpy()
            low = subset[f"{metric}_p10"].to_numpy()
            high = subset[f"{metric}_p90"].to_numpy()
            ax.fill_between(x, low, high, color=color, alpha=0.13, linewidth=0)
            ax.plot(x, mean, color=color, marker="o", markersize=3.5,
                    linewidth=1.8, label=name)
        ax.set_title(f"rank {rank}")
        ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel(r"mean magnitude $/\mathrm{RMS}[a_i]$")
        ax.grid(axis="y", alpha=0.18)
        if rank == 1:
            ax.legend(fontsize=8)
    for pos in range(top_k, rows * cols):
        axes[pos // cols, pos % cols].axis("off")
    fig.suptitle("Top-10 eigenmodes: magnitude calibration by actual percentile", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    finish(fig, figures / "top10_magnitude_calibration.png")


def heatmap(
    ax: plt.Axes,
    values: np.ndarray,
    title: str,
    cmap: str,
    fmt: str,
    norm=None,
    vmin=None,
    vmax=None,
) -> None:
    labels = bin_labels()
    image = ax.imshow(values, aspect="auto", cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(values.shape[0]), np.arange(1, values.shape[0] + 1))
    ax.set_xlabel(r"percentile bin of actual $|a_i|$")
    ax.set_ylabel("eigenmode rank")
    ax.set_title(title)
    midpoint = 0.58 * np.nanmax(np.abs(values))
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            color = "white" if abs(values[row, col]) > midpoint else "black"
            ax.text(col, row, format(values[row, col], fmt), ha="center", va="center",
                    fontsize=7, color=color)
    ax.figure.colorbar(image, ax=ax, fraction=0.035, pad=0.025)


def plot_bias(frame: pd.DataFrame, figures: Path, top_k: int) -> None:
    values = matrix(frame, top_k, "signed_bias_pct")
    limit = float(np.nanmax(np.abs(values)))
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    heatmap(
        ax,
        values,
        "Linear magnitude bias (%)\npositive = over, negative = under",
        "coolwarm",
        ".1f",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
    )
    fig.tight_layout()
    finish(fig, figures / "top10_calibration_bias_heatmap.png")


def plot_error_heatmaps(frame: pd.DataFrame, figures: Path, top_k: int) -> None:
    panels = (
        ("magnitude_mae_over_rms", r"Magnitude MAE $/\mathrm{RMS}[a_i]$" + "\nabsolute scale", "magma", ".2f"),
        ("magnitude_mae_pct", r"Magnitude MAE $/\mathrm{mean}|a_i|$ (%)" + "\nrelative error", "viridis", ".1f"),
        ("coefficient_rmse_over_rms", r"Coefficient RMSE $/\mathrm{RMS}[a_i]$" + "\nabsolute scale", "magma", ".2f"),
        ("coefficient_nrmse_within_bin", "Coefficient NRMSE within bin\nrelative error", "viridis", ".2f"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.0), squeeze=False)
    for ax, (metric, title, cmap, fmt) in zip(axes.ravel(), panels):
        values = matrix(frame, top_k, metric)
        heatmap(ax, values, title, cmap, fmt, vmin=0.0, vmax=float(np.nanmax(values)))
    fig.suptitle("Top-10 eigenmodes: error size by actual percentile", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    finish(fig, figures / "top10_error_heatmaps.png")


def plot_rarity(frame: pd.DataFrame, figures: Path, top_k: int) -> None:
    labels = bin_labels()
    x = np.arange(len(labels))
    arrays = (
        (matrix(frame, top_k, "signed_bias_pct"), "signed magnitude bias (%)", "over (+) / under (-)", True),
        (matrix(frame, top_k, "magnitude_mae_over_rms"), r"magnitude MAE $/\mathrm{RMS}[a_i]$", "absolute error", False),
        (matrix(frame, top_k, "magnitude_mae_pct"), r"magnitude MAE $/\mathrm{mean}|a_i|$ (%)", "relative error", False),
    )
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8))
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, top_k))
    for ax, (values, ylabel, title, zero) in zip(axes, arrays):
        for rank, color in zip(range(1, top_k + 1), colors):
            ax.plot(x, values[rank - 1], color=color, alpha=0.55, linewidth=1.0,
                    marker="o", markersize=2.5, label=f"rank {rank}")
        ax.plot(x, values.mean(axis=0), color="black", linewidth=2.8,
                marker="o", markersize=4, label="rank 1-10 mean")
        if zero:
            ax.axhline(0.0, color=CLR_REF, linestyle="--", linewidth=1.0)
        ax.set_xticks(x, labels, rotation=30, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.18)
    axes[-1].legend(fontsize=7, ncol=2)
    fig.suptitle("Does error grow toward rarer coefficient magnitudes?", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    finish(fig, figures / "top10_error_vs_rarity.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    results_root = args.results_root.resolve()
    output_root = results_root / "extreme_case"
    figures = output_root / "figures"
    tables = output_root / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    files = sorted((results_root / "per_class").glob("class_*_coeffs.npz"))
    if not files:
        raise FileNotFoundError(f"no coefficient dumps under {results_root / 'per_class'}")

    per_class_bins, per_class_regions = collect(files, args.top_k)
    aggregate_bins = aggregate(per_class_bins, ["rank", "bin_label"])
    aggregate_regions = aggregate(per_class_regions, ["rank", "region"])
    per_class_bins.to_csv(tables / "top10_quantile_calibration_per_class.csv", index=False)
    aggregate_bins.to_csv(tables / "top10_quantile_calibration_aggregate.csv", index=False)
    per_class_regions.to_csv(tables / "top10_region_summary_per_class.csv", index=False)
    aggregate_regions.to_csv(tables / "top10_region_summary_aggregate.csv", index=False)
    print(f"[tables] {tables}", flush=True)

    plot_calibration(aggregate_bins, figures, args.top_k)
    plot_bias(aggregate_bins, figures, args.top_k)
    plot_error_heatmaps(aggregate_bins, figures, args.top_k)
    plot_rarity(aggregate_bins, figures, args.top_k)

    summary = aggregate_bins.groupby("bin_label", sort=False)[
        [
            "signed_bias_pct_mean",
            "magnitude_mae_over_rms_mean",
            "magnitude_mae_pct_mean",
            "coefficient_nrmse_within_bin_mean",
        ]
    ].mean().reindex(bin_labels())
    print("\nClass-balanced mean, then averaged over ranks 1-10:", flush=True)
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
