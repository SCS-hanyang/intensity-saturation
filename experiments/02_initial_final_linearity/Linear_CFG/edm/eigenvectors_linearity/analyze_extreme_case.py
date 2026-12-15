#!/usr/bin/env python3
"""Measure whether linear-Heun under- or over-predicts extreme PCA coefficients.

For each class and requested eigenmode, an *actual tail* is the top q fraction
of samples by ``abs(a_i)`` and a *predicted tail* is the corresponding set by
``abs(a_hat_i)``.  The primary question is answered on the actual tail by

    magnitude gap = abs(a_i) - abs(a_hat_i).

A positive gap means that the diffusion coefficient is more extreme than the
linear prediction (linear under-prediction); a negative gap means linear
over-prediction.  Predicted-tail and common-tail controls are reported because
selecting samples by the observed value alone creates a regression-to-the-mean
bias toward apparent under-prediction.

The script only reads the coefficient dumps made by
``analyze_eigen_linearity.py``.  Outputs are written below
``results/extreme_case/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/analyze_extreme_case.py').parent

DEFAULT_RANKS = (1, 2)
TAIL_FRACTIONS = (0.01, 0.05, 0.10)
SELECTIONS = ("actual_tail", "common_tail", "predicted_tail")
SELECTION_LABELS = {
    "actual_tail": r"actual tail: top $|a_i|$",
    "common_tail": "common tail: extreme in both",
    "predicted_tail": r"predicted tail: top $|\hat a_i|$",
}

# Bins of the actual coefficient magnitude.  The final bin is exactly the top 1%.
MAGNITUDE_PERCENTILE_EDGES = (0, 50, 75, 90, 95, 99, 100)

CLR_ACTUAL = "#1f77b4"
CLR_PRED = "#d62728"
CLR_UNDER = "#d95f02"
CLR_OVER = "#1b9e77"
CLR_WRONG_SIGN = "#3f3f3f"
CLR_REF = "#444444"


def parse_ranks(text: str) -> Tuple[int, ...]:
    ranks = tuple(sorted({int(item.strip()) for item in text.split(",") if item.strip()}))
    if not ranks or any(rank < 1 for rank in ranks):
        raise argparse.ArgumentTypeError("ranks must be positive comma-separated integers")
    return ranks


def exact_top_mask(values: np.ndarray, fraction: float) -> np.ndarray:
    """Select exactly round(fraction * N) samples with the largest values."""
    count = max(1, int(round(fraction * values.size)))
    indices = np.argpartition(-values, count - 1)[:count]
    mask = np.zeros(values.size, dtype=bool)
    mask[indices] = True
    return mask


def selection_masks(
    magnitude_actual: np.ndarray,
    magnitude_predicted: np.ndarray,
    fraction: float,
) -> Dict[str, np.ndarray]:
    actual = exact_top_mask(magnitude_actual, fraction)
    predicted = exact_top_mask(magnitude_predicted, fraction)
    return {
        "actual_tail": actual,
        "common_tail": actual & predicted,
        "predicted_tail": predicted,
        "missed_actual": actual & ~predicted,
        "false_alarm": predicted & ~actual,
    }


def subset_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    mask: np.ndarray,
    rms_actual: float,
) -> Dict[str, float]:
    """Return direction and size of the magnitude error on one selected subset."""
    count = int(mask.sum())
    if count == 0:
        return {
            "n_samples": 0,
            "actual_larger_fraction": np.nan,
            "prediction_larger_fraction": np.nan,
            "sign_mismatch_fraction": np.nan,
            "mean_gap_over_rms": np.nan,
            "median_gap_over_rms": np.nan,
            "mean_actual_abs_over_rms": np.nan,
            "mean_predicted_abs_over_rms": np.nan,
            "predicted_to_actual_mean_abs_ratio": np.nan,
        }

    selected_actual = actual[mask]
    selected_predicted = predicted[mask]
    actual_abs = np.abs(selected_actual)
    predicted_abs = np.abs(selected_predicted)
    gap = actual_abs - predicted_abs
    scale = max(float(rms_actual), 1e-30)
    mean_actual_abs = float(actual_abs.mean())
    mean_predicted_abs = float(predicted_abs.mean())

    return {
        "n_samples": count,
        "actual_larger_fraction": float(np.mean(actual_abs > predicted_abs)),
        "prediction_larger_fraction": float(np.mean(actual_abs <= predicted_abs)),
        "sign_mismatch_fraction": float(
            np.mean(np.sign(selected_actual) != np.sign(selected_predicted))
        ),
        "mean_gap_over_rms": float(gap.mean() / scale),
        "median_gap_over_rms": float(np.median(gap) / scale),
        "mean_actual_abs_over_rms": mean_actual_abs / scale,
        "mean_predicted_abs_over_rms": mean_predicted_abs / scale,
        "predicted_to_actual_mean_abs_ratio": mean_predicted_abs
        / max(mean_actual_abs, 1e-30),
    }


def percentile_bin_masks(values: np.ndarray) -> Iterable[Tuple[str, np.ndarray]]:
    """Yield rank-based percentile bins without quantile-boundary ambiguity."""
    order = np.argsort(values, kind="mergesort")
    n_samples = values.size
    for lo, hi in zip(MAGNITUDE_PERCENTILE_EDGES[:-1], MAGNITUDE_PERCENTILE_EDGES[1:]):
        start = int(round(lo / 100.0 * n_samples))
        stop = int(round(hi / 100.0 * n_samples))
        mask = np.zeros(n_samples, dtype=bool)
        mask[order[start:stop]] = True
        yield f"{lo}-{hi}%", mask


def aggregate_with_bands(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
    metric_columns: Sequence[str],
) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    group_key = group_columns[0] if len(group_columns) == 1 else list(group_columns)
    for keys, group in frame.groupby(group_key, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: Dict[str, float] = dict(zip(group_columns, keys))
        for metric in metric_columns:
            values = group[metric].to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(np.nanmean(values))
            row[f"{metric}_p10"] = float(np.nanpercentile(values, 10))
            row[f"{metric}_p90"] = float(np.nanpercentile(values, 90))
        rows.append(row)
    return pd.DataFrame(rows)


def plot_direction(aggregate: pd.DataFrame, figures: Path, ranks: Sequence[int]) -> None:
    """Stack actual-larger vs prediction-larger fractions for three selections."""
    fig, axes = plt.subplots(
        len(ranks), len(SELECTIONS), figsize=(4.2 * len(SELECTIONS), 3.6 * len(ranks)),
        squeeze=False, sharey=True,
    )
    x = np.arange(len(TAIL_FRACTIONS))
    xlabels = [f"top {int(100 * q)}%" for q in TAIL_FRACTIONS]

    for row, rank in enumerate(ranks):
        for col, selection in enumerate(SELECTIONS):
            ax = axes[row, col]
            subset = aggregate[
                (aggregate["rank"] == rank) & (aggregate["selection"] == selection)
            ].sort_values("tail_fraction")
            under = subset["actual_larger_fraction_mean"].to_numpy()
            over = subset["prediction_larger_fraction_mean"].to_numpy()
            wrong_sign = subset["sign_mismatch_fraction_mean"].to_numpy()

            ax.bar(x, under, width=0.68, color=CLR_UNDER,
                   label=r"$|a_i|>|\hat a_i|$: linear under")
            ax.bar(x, over, width=0.68, bottom=under, color=CLR_OVER,
                   label=r"$|a_i|\leq|\hat a_i|$: linear over")
            ax.plot(x, wrong_sign, color=CLR_WRONG_SIGN, marker="x", markersize=7,
                    linewidth=1.2, label="sign mismatch (independent)")
            ax.set_xticks(x, xlabels)
            ax.set_ylim(0.0, 1.04)
            ax.grid(axis="y", alpha=0.18)
            if row == 0:
                ax.set_title(SELECTION_LABELS[selection])
            if col == 0:
                ax.set_ylabel(f"rank {rank}\nfraction of selected samples")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Direction of the magnitude error in extreme coefficients", y=0.995)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    path = figures / "extreme_direction_top12.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"[figure] {path}", flush=True)


def plot_gap(aggregate: pd.DataFrame, figures: Path, ranks: Sequence[int]) -> None:
    """Plot signed magnitude gap; positive values mean linear under-prediction."""
    fig, axes = plt.subplots(1, len(ranks), figsize=(6.0 * len(ranks), 4.5), squeeze=False)
    x = np.arange(len(TAIL_FRACTIONS))
    colors = {
        "actual_tail": "#d95f02",
        "common_tail": "#7570b3",
        "predicted_tail": "#1b9e77",
    }

    for col, rank in enumerate(ranks):
        ax = axes[0, col]
        for selection in SELECTIONS:
            subset = aggregate[
                (aggregate["rank"] == rank) & (aggregate["selection"] == selection)
            ].sort_values("tail_fraction")
            mean = subset["mean_gap_over_rms_mean"].to_numpy()
            low = subset["mean_gap_over_rms_p10"].to_numpy()
            high = subset["mean_gap_over_rms_p90"].to_numpy()
            color = colors[selection]
            ax.fill_between(x, low, high, color=color, alpha=0.14, linewidth=0)
            ax.plot(x, mean, color=color, marker="o", linewidth=2.0,
                    label=SELECTION_LABELS[selection])
        ax.axhline(0.0, color=CLR_REF, linestyle="--", linewidth=1.0)
        ax.set_xticks(x, [f"top {int(100 * q)}%" for q in TAIL_FRACTIONS])
        ax.set_title(f"rank {rank}")
        ax.set_xlabel("tail fraction")
        ax.grid(axis="y", alpha=0.18)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel(r"class mean $(|a_i|-|\hat a_i|)/\mathrm{RMS}[a_i]$")
    fig.suptitle("Magnitude gap in the tail (band: class 10-90 percentile)", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = figures / "extreme_magnitude_gap_top12.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"[figure] {path}", flush=True)


def plot_calibration(calibration: pd.DataFrame, figures: Path, ranks: Sequence[int]) -> None:
    """Compare actual and predicted mean magnitudes across actual-magnitude bins."""
    labels = [
        f"{lo}-{hi}%"
        for lo, hi in zip(MAGNITUDE_PERCENTILE_EDGES[:-1], MAGNITUDE_PERCENTILE_EDGES[1:])
    ]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, len(ranks), figsize=(6.2 * len(ranks), 7.2), squeeze=False)

    for col, rank in enumerate(ranks):
        subset = calibration[calibration["rank"] == rank].copy()
        subset["bin_label"] = pd.Categorical(subset["bin_label"], labels, ordered=True)
        subset = subset.sort_values("bin_label")

        ax = axes[0, col]
        for prefix, color, label in [
            ("mean_actual_abs_over_rms", CLR_ACTUAL, "diffusion actual"),
            ("mean_predicted_abs_over_rms", CLR_PRED, "linear prediction"),
        ]:
            mean = subset[f"{prefix}_mean"].to_numpy()
            low = subset[f"{prefix}_p10"].to_numpy()
            high = subset[f"{prefix}_p90"].to_numpy()
            ax.fill_between(x, low, high, color=color, alpha=0.16, linewidth=0)
            ax.plot(x, mean, color=color, marker="o", linewidth=2.0, label=label)
        ax.set_title(f"rank {rank}")
        ax.set_ylabel(r"mean magnitude $/\,\mathrm{RMS}[a_i]$")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.18)

        ratio_ax = axes[1, col]
        ratio = subset["predicted_to_actual_mean_abs_ratio_mean"].to_numpy()
        low = subset["predicted_to_actual_mean_abs_ratio_p10"].to_numpy()
        high = subset["predicted_to_actual_mean_abs_ratio_p90"].to_numpy()
        ratio_ax.fill_between(x, low, high, color="#9467bd", alpha=0.16, linewidth=0)
        ratio_ax.plot(x, ratio, color="#9467bd", marker="o", linewidth=2.0)
        ratio_ax.axhline(1.0, color=CLR_REF, linestyle="--", linewidth=1.0)
        ratio_ax.set_ylabel(r"mean $|\hat a_i|$ / mean $|a_i|$")
        ratio_ax.grid(axis="y", alpha=0.18)

        for target in (ax, ratio_ax):
            target.set_xticks(x, labels, rotation=30, ha="right")
            target.set_xlabel(r"percentile bin of actual $|a_i|$")

    fig.suptitle("Magnitude calibration from the bulk to the extreme 1%", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = figures / "magnitude_calibration_by_actual_quantile_top12.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"[figure] {path}", flush=True)


def plot_scatter(
    scatter_payload: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    figures: Path,
    ranks: Sequence[int],
) -> None:
    """Pooled class-normalised scatter, highlighting actual top-1% samples."""
    fig, axes = plt.subplots(1, len(ranks), figsize=(5.4 * len(ranks), 5.0), squeeze=False)
    for col, rank in enumerate(ranks):
        actual, predicted, is_tail = scatter_payload[rank]
        ax = axes[0, col]
        ax.hexbin(actual, predicted, gridsize=80, bins="log", cmap="Blues", mincnt=1,
                  linewidths=0)
        ax.scatter(actual[is_tail], predicted[is_tail], s=7, facecolors="none",
                   edgecolors="#ff7f0e", alpha=0.28, linewidths=0.45,
                   label="actual top 1%")
        limit = float(np.percentile(np.abs(np.concatenate([actual, predicted])), 99.9))
        ax.plot([-limit, limit], [-limit, limit], color=CLR_REF, linestyle="--",
                linewidth=1.1, label="identity")
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        ax.set_title(f"rank {rank}")
        ax.set_xlabel(r"actual $a_i/\mathrm{RMS}[a_i]$")
        ax.set_ylabel(r"linear $\hat a_i/\mathrm{RMS}[a_i]$")
        ax.legend(fontsize=8)
    fig.suptitle("Per-sample coefficient prediction; orange marks actual extremes", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = figures / "extreme_scatter_top12.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"[figure] {path}", flush=True)


def collect_results(
    files: Sequence[Path],
    ranks: Sequence[int],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    tail_rows: List[Dict[str, float]] = []
    calibration_rows: List[Dict[str, float]] = []
    scatter_actual: Dict[int, List[np.ndarray]] = {rank: [] for rank in ranks}
    scatter_predicted: Dict[int, List[np.ndarray]] = {rank: [] for rank in ranks}
    scatter_tail: Dict[int, List[np.ndarray]] = {rank: [] for rank in ranks}

    for path in files:
        class_idx = int(path.name.split("_")[1])
        with np.load(path) as data:
            coeff_actual = data["coeff_gen"].astype(np.float64)
            coeff_predicted = data["coeff_pred"].astype(np.float64)
        top_k = coeff_actual.shape[1]
        missing = [rank for rank in ranks if rank > top_k]
        if missing:
            raise ValueError(f"{path} has {top_k} modes, missing requested ranks {missing}")

        for rank in ranks:
            actual = coeff_actual[:, rank - 1]
            predicted = coeff_predicted[:, rank - 1]
            actual_abs = np.abs(actual)
            predicted_abs = np.abs(predicted)
            rms_actual = float(np.sqrt(np.mean(actual**2)))

            for fraction in TAIL_FRACTIONS:
                for selection, mask in selection_masks(
                    actual_abs, predicted_abs, fraction
                ).items():
                    tail_rows.append(
                        {
                            "class_idx": class_idx,
                            "rank": rank,
                            "tail_fraction": fraction,
                            "selection": selection,
                            **subset_metrics(actual, predicted, mask, rms_actual),
                        }
                    )

            for bin_label, mask in percentile_bin_masks(actual_abs):
                metrics = subset_metrics(actual, predicted, mask, rms_actual)
                calibration_rows.append(
                    {
                        "class_idx": class_idx,
                        "rank": rank,
                        "bin_label": bin_label,
                        **metrics,
                    }
                )

            normalised_actual = actual / max(rms_actual, 1e-30)
            normalised_predicted = predicted / max(rms_actual, 1e-30)
            scatter_actual[rank].append(normalised_actual)
            scatter_predicted[rank].append(normalised_predicted)
            scatter_tail[rank].append(exact_top_mask(actual_abs, 0.01))

        print(f"[class {class_idx}] done", flush=True)

    scatter = {
        rank: (
            np.concatenate(scatter_actual[rank]),
            np.concatenate(scatter_predicted[rank]),
            np.concatenate(scatter_tail[rank]),
        )
        for rank in ranks
    }
    return pd.DataFrame(tail_rows), pd.DataFrame(calibration_rows), scatter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--ranks", type=parse_ranks, default=DEFAULT_RANKS,
                        help="comma-separated eigenmode ranks")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_root = args.results_root.resolve()
    output_root = results_root / "extreme_case"
    figures = output_root / "figures"
    tables = output_root / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    files = sorted((results_root / "per_class").glob("class_*_coeffs.npz"))
    if not files:
        raise FileNotFoundError(
            f"no coefficient dumps under {results_root / 'per_class'}; "
            "rerun analyze_eigen_linearity.py without --no-save-coeffs"
        )

    ranks = tuple(args.ranks)
    per_class, calibration_per_class, scatter = collect_results(files, ranks)

    metric_columns = [
        "n_samples",
        "actual_larger_fraction",
        "prediction_larger_fraction",
        "sign_mismatch_fraction",
        "mean_gap_over_rms",
        "median_gap_over_rms",
        "mean_actual_abs_over_rms",
        "mean_predicted_abs_over_rms",
        "predicted_to_actual_mean_abs_ratio",
    ]
    aggregate = aggregate_with_bands(
        per_class, ["rank", "tail_fraction", "selection"], metric_columns
    )
    calibration_aggregate = aggregate_with_bands(
        calibration_per_class, ["rank", "bin_label"], metric_columns
    )

    per_class.to_csv(tables / "tail_direction_per_class.csv", index=False)
    aggregate.to_csv(tables / "tail_direction_aggregate.csv", index=False)
    calibration_per_class.to_csv(tables / "magnitude_bins_per_class.csv", index=False)
    calibration_aggregate.to_csv(tables / "magnitude_bins_aggregate.csv", index=False)

    metadata = {
        "n_classes": len(files),
        "ranks": list(ranks),
        "tail_fractions": list(TAIL_FRACTIONS),
        "primary_selection": "actual_tail",
        "magnitude_gap": "abs(a_i) - abs(a_hat_i); positive means linear under-prediction",
        "normalisation": "per-class RMS[a_i]",
        "controls": {
            "common_tail": "top-q by both abs(a_i) and abs(a_hat_i)",
            "predicted_tail": "top-q by abs(a_hat_i)",
            "missed_actual": "actual-tail minus predicted-tail",
            "false_alarm": "predicted-tail minus actual-tail",
        },
    }
    with (output_root / "metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"[tables] {tables}", flush=True)
    plot_direction(aggregate, figures, ranks)
    plot_gap(aggregate, figures, ranks)
    plot_calibration(calibration_aggregate, figures, ranks)
    plot_scatter(scatter, figures, ranks)

    primary = aggregate[
        (aggregate["selection"] == "actual_tail")
        & aggregate["rank"].isin(ranks)
    ][
        [
            "rank", "tail_fraction", "actual_larger_fraction_mean",
            "prediction_larger_fraction_mean", "sign_mismatch_fraction_mean",
            "mean_gap_over_rms_mean", "predicted_to_actual_mean_abs_ratio_mean",
        ]
    ].sort_values(["rank", "tail_fraction"])
    print("\nActual-tail summary (class-balanced mean):", flush=True)
    print(primary.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
