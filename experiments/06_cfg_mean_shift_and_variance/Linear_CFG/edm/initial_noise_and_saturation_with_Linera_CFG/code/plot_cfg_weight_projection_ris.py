#!/usr/bin/env python3
"""Plot mean RIS coverage against initial-noise projections across CFG weights."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/initial_noise_and_saturation_with_Linera_CFG/code/plot_cfg_weight_projection_ris.py').parent
DEFAULT_PROJECTION_ROOT = SCRIPT_DIR / "results"
DEFAULT_CFG_ROOT = SCRIPT_DIR / "results" / "cfg_ris" / "cfg_ris_mask_prediction"
DEFAULT_OUTPUT_STEM = (
    SCRIPT_DIR / "results" / "figures" / "main_projection_ris_cfg_weights"
)
DEFAULT_TABLE = (
    SCRIPT_DIR
    / "results"
    / "tables"
    / "cfg_weight_projection_ris_bin_summary.csv"
)
DEFAULT_OVERALL_TABLE = (
    SCRIPT_DIR / "results" / "tables" / "cfg_weight_ris_coverage_summary.csv"
)
DEFAULT_PER_CLASS_TABLE = (
    SCRIPT_DIR
    / "results"
    / "tables"
    / "cfg_weight_projection_ris_bins_per_class.csv"
)
DEFAULT_PER_CLASS_FIGURES_ROOT = (
    SCRIPT_DIR / "results" / "figures" / "cfg_weight_projection_ris_per_class"
)
DEFAULT_CLASS_GRID_STEM = (
    SCRIPT_DIR
    / "results"
    / "figures"
    / "main_projection_ris_cfg_weights_47_classes"
)
DEFAULT_CENTERED_CLASS_GRID_STEM = (
    SCRIPT_DIR
    / "results"
    / "figures"
    / "main_projection_ris_cfg_weights_47_classes_centered"
)
DEFAULT_WEIGHTS = (1.0, 2.0, 2.5, 3.0, 5.0, 8.0)
DEFAULT_RANKS = (1, 2, 3, 4, 5)
SIGNED_EDGES = np.asarray(
    [
        -np.inf,
        -3.0,
        -2.5,
        -2.0,
        -1.5,
        -1.0,
        -0.5,
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        2.5,
        3.0,
        np.inf,
    ],
    dtype=np.float64,
)
N_PIXELS = 64 * 64


@dataclass(frozen=True)
class ClassStatistics:
    """Sufficient statistics for one class, preserving it as a bootstrap unit."""

    class_idx: int
    n_samples: int
    count: np.ndarray
    z_sum: np.ndarray
    coverage_sum: np.ndarray
    overall_coverage_sum: np.ndarray


def parse_float_list(value: str) -> tuple[float, ...]:
    values = tuple(float(token.strip()) for token in value.split(",") if token.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected a comma-separated float list")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("weights must be unique")
    return values


def parse_rank_list(value: str) -> tuple[int, ...]:
    ranks = tuple(int(token.strip()) for token in value.split(",") if token.strip())
    if not ranks or min(ranks) < 1:
        raise argparse.ArgumentTypeError("ranks must be positive integers")
    if len(set(ranks)) != len(ranks):
        raise argparse.ArgumentTypeError("ranks must be unique")
    return ranks


def locate(values: np.ndarray, target: float, label: str, path: Path) -> int:
    matches = np.flatnonzero(np.isclose(values, target, rtol=0.0, atol=1e-12))
    if len(matches) != 1:
        raise ValueError(f"{path} has {len(matches)} matches for {label}={target:g}")
    return int(matches[0])


def load_class_statistics(
    projection_root: Path,
    cfg_root: Path,
    weights: Sequence[float],
    ranks: Sequence[int],
    alpha: float,
    expected_classes: int,
    center_projections: bool = False,
) -> list[ClassStatistics]:
    """Join stored CFG RIS counts to same-class, same-seed z projections."""
    cfg_paths = sorted((cfg_root / "raw").glob("class_*.npz"))
    if not cfg_paths:
        raise FileNotFoundError(f"no CFG raw files under {cfg_root / 'raw'}")

    output: list[ClassStatistics] = []
    n_bins = len(SIGNED_EDGES) - 1
    for cfg_path in cfg_paths:
        with np.load(cfg_path) as cfg:
            stored_weights = cfg["weights"].astype(np.float64)
            if not all(
                np.any(np.isclose(stored_weights, weight, rtol=0.0, atol=1e-12))
                for weight in weights
            ):
                continue

            class_idx = int(cfg["class_idx"])
            seeds = cfg["seeds"].astype(np.int64)
            thresholds = cfg["ris_thresholds"].astype(np.float64)
            threshold_index = locate(thresholds, alpha, "RIS threshold", cfg_path)
            weight_indices = [
                locate(stored_weights, weight, "CFG weight", cfg_path)
                for weight in weights
            ]
            actual_count = cfg["actual_count"][weight_indices, threshold_index].astype(
                np.float64
            )

        if actual_count.shape != (len(weights), len(seeds)):
            raise ValueError(f"unexpected actual_count shape in {cfg_path}")
        if (
            not np.isfinite(actual_count).all()
            or np.any(actual_count < 0)
            or np.any(actual_count > N_PIXELS)
        ):
            raise ValueError(f"invalid RIS pixel counts in {cfg_path}")

        projection_path = projection_root / "raw" / f"class_{class_idx:03d}.npz"
        if not projection_path.is_file():
            raise FileNotFoundError(
                f"missing z projections for CFG class {class_idx}: {projection_path}"
            )
        with np.load(projection_path) as projection:
            if int(projection["class_idx"]) != class_idx:
                raise ValueError(f"class mismatch in {projection_path}")
            projection_seeds = projection["seed_values"].astype(np.int64)
            if not np.array_equal(projection_seeds, seeds):
                raise ValueError(
                    f"seed order mismatch between {cfg_path} and {projection_path}"
                )
            stored_ranks = projection["top_ranks"].astype(np.int64)
            rank_indices = [
                locate(stored_ranks, float(rank), "projection rank", projection_path)
                for rank in ranks
            ]
            z = projection["z_top"][:, rank_indices].astype(np.float64)
            if center_projections:
                sigma_t = float(projection["sigma_t"])
                if not np.isfinite(sigma_t) or sigma_t <= 0.0:
                    raise ValueError(f"invalid sigma_t in {projection_path}")
                mu_projection = projection["mu_projection_top"][rank_indices].astype(
                    np.float64
                )
                # Keep the dimensionless z-axis used by the original figure, but
                # center x_T by its class mean before projecting:
                # u_i^T (x_T - mu_c) / sigma_T.
                z = z - mu_projection[None, :] / sigma_t

        if z.shape != (len(seeds), len(ranks)) or not np.isfinite(z).all():
            raise ValueError(f"invalid z projection array in {projection_path}")

        coverage = actual_count / N_PIXELS
        count = np.zeros((len(ranks), n_bins), dtype=np.int64)
        z_sum = np.zeros((len(ranks), n_bins), dtype=np.float64)
        coverage_sum = np.zeros(
            (len(weights), len(ranks), n_bins), dtype=np.float64
        )
        for rank_index in range(len(ranks)):
            bin_index = np.digitize(z[:, rank_index], SIGNED_EDGES[1:-1], right=False)
            count[rank_index] = np.bincount(bin_index, minlength=n_bins)
            z_sum[rank_index] = np.bincount(
                bin_index, weights=z[:, rank_index], minlength=n_bins
            )
            for weight_index in range(len(weights)):
                coverage_sum[weight_index, rank_index] = np.bincount(
                    bin_index,
                    weights=coverage[weight_index],
                    minlength=n_bins,
                )
        if not np.all(count.sum(axis=1) == len(seeds)):
            raise AssertionError(f"z bins do not partition samples in {projection_path}")
        output.append(
            ClassStatistics(
                class_idx=class_idx,
                n_samples=len(seeds),
                count=count,
                z_sum=z_sum,
                coverage_sum=coverage_sum,
                overall_coverage_sum=coverage.sum(axis=1),
            )
        )

    if len(output) != expected_classes:
        raise ValueError(
            f"expected {expected_classes} classes containing all requested weights, "
            f"found {len(output)}"
        )
    print(
        f"[load] classes={len(output)} samples={sum(row.n_samples for row in output):,} "
        f"weights={list(weights)} ranks={list(ranks)} alpha={alpha:g} "
        f"centered={center_projections}",
        flush=True,
    )
    return output


def summarize(
    statistics: Sequence[ClassStatistics],
    bootstrap: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Pool samples for point estimates and class-bootstrap uncertainty intervals."""
    class_count = np.stack([row.count for row in statistics], axis=0)
    class_z_sum = np.stack([row.z_sum for row in statistics], axis=0)
    class_coverage_sum = np.stack(
        [row.coverage_sum for row in statistics], axis=0
    )
    class_overall_sum = np.stack(
        [row.overall_coverage_sum for row in statistics], axis=0
    )
    class_n = np.asarray([row.n_samples for row in statistics], dtype=np.int64)

    count = class_count.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_z = class_z_sum.sum(axis=0) / count
        mean_coverage = class_coverage_sum.sum(axis=0) / count[None, :, :]
    overall_mean = class_overall_sum.sum(axis=0) / class_n.sum()

    rng = np.random.default_rng(seed)
    multiplicity = rng.multinomial(
        len(statistics),
        np.full(len(statistics), 1.0 / len(statistics)),
        size=bootstrap,
    )
    bootstrap_count = np.einsum("bc,crk->brk", multiplicity, class_count)
    bootstrap_coverage_sum = np.einsum(
        "bc,cwrk->bwrk", multiplicity, class_coverage_sum
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        bootstrap_coverage = (
            bootstrap_coverage_sum / bootstrap_count[:, None, :, :]
        )
    bootstrap_overall_sum = multiplicity @ class_overall_sum
    bootstrap_n = multiplicity @ class_n
    bootstrap_overall = bootstrap_overall_sum / bootstrap_n[:, None]

    return {
        "count": count,
        "mean_z": mean_z,
        "mean_coverage": mean_coverage,
        "mean_coverage_ci_low": np.nanpercentile(
            bootstrap_coverage, 2.5, axis=0
        ),
        "mean_coverage_ci_high": np.nanpercentile(
            bootstrap_coverage, 97.5, axis=0
        ),
        "overall_mean_coverage": overall_mean,
        "overall_mean_coverage_ci_low": np.nanpercentile(
            bootstrap_overall, 2.5, axis=0
        ),
        "overall_mean_coverage_ci_high": np.nanpercentile(
            bootstrap_overall, 97.5, axis=0
        ),
    }


def save_tables(
    table_path: Path,
    overall_table_path: Path,
    statistics: Sequence[ClassStatistics],
    weights: Sequence[float],
    ranks: Sequence[int],
    alpha: float,
    summary: dict[str, np.ndarray],
) -> None:
    n_classes = len(statistics)
    n_samples = sum(row.n_samples for row in statistics)
    rows: list[dict[str, float | int]] = []
    for weight_index, weight in enumerate(weights):
        for rank_index, rank in enumerate(ranks):
            for bin_index in range(len(SIGNED_EDGES) - 1):
                rows.append(
                    {
                        "weight": weight,
                        "formula_gamma": weight - 1.0,
                        "ris_threshold": alpha,
                        "n_classes": n_classes,
                        "n_samples": int(summary["count"][rank_index, bin_index]),
                        "rank": rank,
                        "bin_index": bin_index,
                        "bin_left": SIGNED_EDGES[bin_index],
                        "bin_right": SIGNED_EDGES[bin_index + 1],
                        "mean_z": summary["mean_z"][rank_index, bin_index],
                        "mean_coverage": summary["mean_coverage"][
                            weight_index, rank_index, bin_index
                        ],
                        "mean_coverage_ci_low": summary[
                            "mean_coverage_ci_low"
                        ][weight_index, rank_index, bin_index],
                        "mean_coverage_ci_high": summary[
                            "mean_coverage_ci_high"
                        ][weight_index, rank_index, bin_index],
                    }
                )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table_path, index=False)

    overall_rows = []
    for weight_index, weight in enumerate(weights):
        overall_rows.append(
            {
                "weight": weight,
                "formula_gamma": weight - 1.0,
                "ris_threshold": alpha,
                "n_classes": n_classes,
                "n_samples": n_samples,
                "mean_coverage": summary["overall_mean_coverage"][weight_index],
                "mean_coverage_ci_low": summary["overall_mean_coverage_ci_low"][
                    weight_index
                ],
                "mean_coverage_ci_high": summary[
                    "overall_mean_coverage_ci_high"
                ][weight_index],
            }
        )
    overall_table_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(overall_rows).to_csv(overall_table_path, index=False)
    print(f"[table] {table_path}", flush=True)
    print(f"[table] {overall_table_path}", flush=True)


def save_per_class_table(
    table_path: Path,
    statistics: Sequence[ClassStatistics],
    weights: Sequence[float],
    ranks: Sequence[int],
    alpha: float,
) -> None:
    rows: list[dict[str, float | int]] = []
    for statistic in statistics:
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_z = statistic.z_sum / statistic.count
            mean_coverage = statistic.coverage_sum / statistic.count[None, :, :]
        for weight_index, weight in enumerate(weights):
            for rank_index, rank in enumerate(ranks):
                for bin_index in range(len(SIGNED_EDGES) - 1):
                    rows.append(
                        {
                            "class_idx": statistic.class_idx,
                            "weight": weight,
                            "formula_gamma": weight - 1.0,
                            "ris_threshold": alpha,
                            "rank": rank,
                            "bin_index": bin_index,
                            "bin_left": SIGNED_EDGES[bin_index],
                            "bin_right": SIGNED_EDGES[bin_index + 1],
                            "n_samples": int(statistic.count[rank_index, bin_index]),
                            "mean_z": mean_z[rank_index, bin_index],
                            "mean_coverage": mean_coverage[
                                weight_index, rank_index, bin_index
                            ],
                        }
                    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table_path, index=False)
    print(f"[table] {table_path}", flush=True)


def weight_styles(weights: Sequence[float]) -> list[dict[str, object]]:
    n_nonreference = sum(
        not math.isclose(weight, 1.0, rel_tol=0.0, abs_tol=1e-12)
        for weight in weights
    )
    colors = plt.cm.plasma(np.linspace(0.12, 0.88, max(n_nonreference, 1)))
    color_index = 0
    styles: list[dict[str, object]] = []
    for weight in weights:
        if math.isclose(weight, 1.0, rel_tol=0.0, abs_tol=1e-12):
            styles.append(
                {
                    "color": "#333333",
                    "linestyle": "--",
                    "label": r"$w=1$ (reference)",
                }
            )
        else:
            styles.append(
                {
                    "color": colors[color_index],
                    "linestyle": "-",
                    "label": rf"$w={weight:g}$",
                }
            )
            color_index += 1
    return styles


def class_curve_arrays(
    statistic: ClassStatistics,
) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_z = statistic.z_sum / statistic.count
        mean_coverage = statistic.coverage_sum / statistic.count[None, :, :]
    return mean_z, mean_coverage


def class_y_max(mean_coverage: np.ndarray) -> float:
    maximum = min(1.0, 1.04 * float(np.nanmax(mean_coverage)))
    return min(1.0, max(0.10, math.ceil(maximum * 10.0) / 10.0))


def legend_handles(styles: Sequence[dict[str, object]]) -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            color=style["color"],
            linestyle=style["linestyle"],
            marker="o",
            markersize=3.0,
            linewidth=1.8,
            label=str(style["label"]),
        )
        for style in styles
    ]


def draw_class_row(
    axes: Sequence[plt.Axes],
    statistic: ClassStatistics,
    weights: Sequence[float],
    ranks: Sequence[int],
    styles: Sequence[dict[str, object]],
    *,
    linewidth: float,
    markersize: float,
    show_column_titles: bool,
    show_x_labels: bool,
    center_projections: bool = False,
) -> None:
    mean_z, mean_coverage = class_curve_arrays(statistic)
    y_max = class_y_max(mean_coverage)
    for rank_index, (axis, rank) in enumerate(zip(axes, ranks, strict=True)):
        for weight_index, _ in enumerate(weights):
            x = mean_z[rank_index]
            y = mean_coverage[weight_index, rank_index]
            valid = np.isfinite(x) & np.isfinite(y)
            style = styles[weight_index]
            axis.plot(
                x[valid],
                y[valid],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=linewidth,
                marker="o",
                markersize=markersize,
                markeredgewidth=0.0,
            )
        axis.axvline(-2.0, color="0.62", linestyle=":", linewidth=0.65)
        axis.axvline(2.0, color="0.62", linestyle=":", linewidth=0.65)
        axis.set_xlim(-3.5, 3.5)
        axis.set_ylim(0.0, y_max)
        axis.grid(axis="y", alpha=0.13)
        if show_column_titles:
            axis.set_title(rf"$u_{{{rank}}}$")
        if show_x_labels:
            if center_projections:
                axis.set_xlabel(
                    rf"$u_{{{rank}}}^\top(x_T-\mu_c)/\sigma_T$"
                )
            else:
                axis.set_xlabel(rf"$z_{{{rank}}}$")


def plot_individual_classes(
    figures_root: Path,
    statistics: Sequence[ClassStatistics],
    weights: Sequence[float],
    ranks: Sequence[int],
    alpha: float,
    center_projections: bool = False,
) -> None:
    figures_root.mkdir(parents=True, exist_ok=True)
    styles = weight_styles(weights)
    handles = legend_handles(styles)
    for statistic in statistics:
        figure, axes = plt.subplots(
            1,
            len(ranks),
            figsize=(3.35 * len(ranks), 4.15),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        axes_flat = axes.reshape(-1)
        draw_class_row(
            axes_flat,
            statistic,
            weights,
            ranks,
            styles,
            linewidth=1.8,
            markersize=3.0,
            show_column_titles=True,
            show_x_labels=True,
            center_projections=center_projections,
        )
        axes_flat[0].set_ylabel("mean RIS coverage")
        axes_flat[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        figure.suptitle(
            f"Class {statistic.class_idx:03d}: mean RIS coverage vs. initial-noise "
            f"projection\n{statistic.n_samples:,} matched seeds; absolute RGB RIS "
            rf"threshold $\alpha={alpha:g}$",
            y=1.02,
        )
        figure.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.86),
            ncol=len(weights),
            frameon=False,
            fontsize=9,
        )
        figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.83))
        output_stem = figures_root / f"class_{statistic.class_idx:03d}"
        figure.savefig(output_stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
        figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(figure)
    print(
        f"[figures] {len(statistics)} per-class PNG/PDF pairs under {figures_root}",
        flush=True,
    )


def arrow_magnitude_scales(values: np.ndarray) -> np.ndarray:
    """Map absolute magnitudes globally to 0.5--1.5 times the old length."""
    magnitude = np.abs(np.asarray(values, dtype=np.float64))
    if not np.isfinite(magnitude).all() or magnitude.size == 0:
        raise ValueError("arrow magnitudes must be nonempty and finite")
    low, high = magnitude.min(), magnitude.max()
    if high == low:
        return np.ones_like(magnitude)
    return 0.5 + (magnitude - low) / (high - low)


def draw_direction_arrows(axis, mean_shift, eigenvalue_difference, scales=(1.0, 1.0), show_values=True):
    """Draw signed mean/variance arrows using externally normalized lengths."""
    arrow_style = dict(
        arrowstyle="->", color="black", lw=1.5,
        mutation_scale=10, shrinkA=0, shrinkB=0,
    )
    # Normalize independently across all displayed classes and ranks.
    # Axes fractions keep lengths independent of row-specific y limits.
    mean_scale, covariance_scale = scales
    if mean_shift != 0:
        half_length = 0.14 * mean_scale * np.sign(mean_shift)
        start, end = 0.5 - half_length, 0.5 + half_length
        axis.annotate(
            "", xy=(end, 0.84), xytext=(start, 0.84),
            xycoords="axes fraction", arrowprops=arrow_style,
            zorder=10,
        )
    if eigenvalue_difference != 0:
        half_length = 0.15 * covariance_scale * np.sign(eigenvalue_difference)
        start, end = 0.71 - half_length, 0.71 + half_length
        for x in (0.055, 0.945):
            axis.annotate(
                "", xy=(x, end), xytext=(x, start),
                xycoords="axes fraction", arrowprops=arrow_style,
                zorder=10,
            )
    if show_values:
        label_style = dict(
            transform=axis.transAxes, fontsize=5.8, zorder=11,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.3),
        )
        axis.text(
            0.5, 0.88, f"{mean_shift:+.3g}",
            ha="center", va="bottom", **label_style,
        )
        for x, alignment in ((0.09, "left"), (0.91, "right")):
            axis.text(
                x, 0.71, f"{eigenvalue_difference:+.3g}",
                ha=alignment, va="center", **label_style,
            )


def plot_class_grid(
    output_stem: Path,
    statistics: Sequence[ClassStatistics],
    weights: Sequence[float],
    ranks: Sequence[int],
    alpha: float,
    center_projections: bool = False,
    direction_arrows: dict[tuple[int, int], tuple[float, float]] | None = None,
    scale_arrow_magnitudes: bool = False,
    arrow_caption: str | None = None,
    direction_arrow_scales: dict[tuple[int, int], tuple[float, float]] | None = None,
    panel_annotations: dict[tuple[int, int], str] | None = None,
    title_override: str | None = None,
    magnitude_note_override: str | None = None,
) -> None:
    styles = weight_styles(weights)
    arrow_scales = {}
    if direction_arrows is not None and scale_arrow_magnitudes:
        keys = [(stat.class_idx, rank) for stat in statistics for rank in ranks]
        values = np.asarray([direction_arrows[key] for key in keys])
        scales = np.column_stack([
            arrow_magnitude_scales(values[:, i]) for i in range(2)
        ])
        arrow_scales = dict(zip(keys, scales, strict=True))
    if direction_arrow_scales is not None:
        arrow_scales = direction_arrow_scales
    figure, axes = plt.subplots(
        len(statistics),
        len(ranks),
        figsize=(4.2 if len(ranks) == 1 else 3.0 * len(ranks), 1.16 * len(statistics) + 2.0),
        sharex=True,
        squeeze=False,
    )
    for row_index, statistic in enumerate(statistics):
        draw_class_row(
            axes[row_index],
            statistic,
            weights,
            ranks,
            styles,
            linewidth=0.85,
            markersize=1.25,
            show_column_titles=row_index == 0,
            show_x_labels=row_index == len(statistics) - 1,
            center_projections=center_projections,
        )
        _, mean_coverage = class_curve_arrays(statistic)
        y_max = class_y_max(mean_coverage)
        for column_index, axis in enumerate(axes[row_index]):
            if panel_annotations is not None:
                axis.text(
                    0.5, 0.65, panel_annotations[statistic.class_idx, ranks[column_index]],
                    transform=axis.transAxes, ha="center", va="center", fontsize=7,
                    zorder=12,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0),
                )
            if direction_arrows is not None:
                mean_shift, eigenvalue_difference = direction_arrows[
                    statistic.class_idx, ranks[column_index]
                ]
                draw_direction_arrows(
                    axis, mean_shift, eigenvalue_difference,
                    arrow_scales.get((statistic.class_idx, ranks[column_index]), (1.0, 1.0)),
                    show_values=scale_arrow_magnitudes,
                )
            axis.set_yticks([0.0, y_max / 2.0, y_max])
            axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            axis.tick_params(
                axis="both",
                which="major",
                labelsize=5.8,
                length=2.0,
                width=0.5,
                labelleft=column_index == 0,
                labelbottom=row_index == len(statistics) - 1,
            )
            for spine in axis.spines.values():
                spine.set_linewidth(0.55)
        axes[row_index, 0].set_ylabel(
            f"class {statistic.class_idx:03d}\ncoverage",
            fontsize=6.2,
            rotation=90,
            labelpad=3.0,
        )

    projection_text = (
        "class-centered initial-noise projection"
        if center_projections
        else "initial-noise projection"
    )
    grid_title = (
        f"Per-class mean RIS coverage vs. {projection_text} across CFG weights\n"
        f"{len(statistics)} rows = {len(statistics)} classes; absolute RGB RIS "
        rf"threshold $\alpha={alpha:g}$; row-specific y-axis ranges"
    )
    if len(ranks) == 1:
        grid_title = (
            f"Per-class mean RIS coverage across CFG weights\n"
            f"{projection_text}\n"
            rf"{len(statistics)} classes; RIS threshold $\alpha={alpha:g}$; row-specific y ranges"
        )
    figure.suptitle(
        title_override if title_override is not None else grid_title,
        y=0.998,
        fontsize=8.5 if len(ranks) == 1 else 13,
    )
    figure.legend(
        handles=legend_handles(styles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.982),
        ncol=min(3, len(weights)) if len(ranks) == 1 else len(weights),
        frameon=False,
        fontsize=8,
    )
    if direction_arrows is not None:
        magnitude_note = (
            "\nLengths: 0.5 + (|value| - min)/(max - min) times original; separate global scales over all 235 panels; labels: signed values"
            if scale_arrow_magnitudes else ""
        )
        if len(ranks) == 1 and scale_arrow_magnitudes:
            magnitude_note = "\nLengths: 0.5-1.5x; original 235-panel scales retained."
        if magnitude_note_override is not None:
            magnitude_note = magnitude_note_override
        figure.text(
            0.535, 0.972,
            (arrow_caption if arrow_caption is not None else r"Center: $\mathrm{sign}[u_{c,i}^{\top}(\mu_c-\mu_{uc})]$ (positive: right; negative: left)"
            "\n"
            r"Sides: $\mathrm{sign}(\lambda_{c,i}-\lambda_{uc,i})$ (positive: up; negative: down); eigenvalues ranked separately")
            + magnitude_note,
            ha="center", va="center", fontsize=7 if len(ranks) == 1 else 8,
        )
    figure.subplots_adjust(
        left=0.075,
        right=0.995,
        bottom=0.018,
        top=0.965,
        hspace=0.22,
        wspace=0.08,
    )
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=170, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)
    print(f"[figure] {output_stem.with_suffix('.pdf')}", flush=True)


def plot_summary(
    output_stem: Path,
    statistics: Sequence[ClassStatistics],
    weights: Sequence[float],
    ranks: Sequence[int],
    alpha: float,
    summary: dict[str, np.ndarray],
    center_projections: bool = False,
) -> None:
    figure, axes = plt.subplots(
        1,
        len(ranks),
        figsize=(3.35 * len(ranks), 4.35),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes_flat = axes.reshape(-1)
    n_nonreference = sum(
        not math.isclose(weight, 1.0, rel_tol=0.0, abs_tol=1e-12)
        for weight in weights
    )
    nonreference_colors = plt.cm.plasma(
        np.linspace(0.12, 0.88, max(n_nonreference, 1))
    )
    color_index = 0
    handles = []
    labels = []

    for weight_index, weight in enumerate(weights):
        is_reference = math.isclose(weight, 1.0, rel_tol=0.0, abs_tol=1e-12)
        if is_reference:
            color = "#333333"
            linestyle = "--"
            linewidth = 2.0
            label = r"$w=1$ (reference)"
        else:
            color = nonreference_colors[color_index]
            color_index += 1
            linestyle = "-"
            linewidth = 1.9
            label = rf"$w={weight:g}$"

        for rank_index, rank in enumerate(ranks):
            axis = axes_flat[rank_index]
            x = summary["mean_z"][rank_index]
            mean = summary["mean_coverage"][weight_index, rank_index]
            low = summary["mean_coverage_ci_low"][weight_index, rank_index]
            high = summary["mean_coverage_ci_high"][weight_index, rank_index]
            valid = np.isfinite(x) & np.isfinite(mean)
            axis.fill_between(
                x[valid], low[valid], high[valid], color=color, alpha=0.055
            )
            (line,) = axis.plot(
                x[valid],
                mean[valid],
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                marker="o",
                markersize=3.0,
                markeredgewidth=0.0,
            )
            if rank_index == 0:
                handles.append(line)
                labels.append(label)

    maximum = float(np.nanmax(summary["mean_coverage_ci_high"]))
    y_max = min(1.0, max(0.10, math.ceil(maximum * 20.0) / 20.0))
    for rank_index, (axis, rank) in enumerate(zip(axes_flat, ranks, strict=True)):
        axis.axvline(-2.0, color="0.58", linestyle=":", linewidth=1.0)
        axis.axvline(2.0, color="0.58", linestyle=":", linewidth=1.0)
        axis.set_xlim(-3.5, 3.5)
        axis.set_ylim(0.0, y_max)
        axis.set_title(rf"$u_{{{rank}}}$")
        if center_projections:
            axis.set_xlabel(
                rf"$u_{{{rank}}}^\top(x_T-\mu_c)/\sigma_T$"
            )
        else:
            axis.set_xlabel(rf"$z_{{{rank}}}=u_{{{rank}}}^\top x_T/\sigma_T$")
        axis.grid(axis="y", alpha=0.16)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        if rank_index == 0:
            axis.set_ylabel("mean RIS coverage")

    sample_counts = sorted({row.n_samples for row in statistics})
    if len(sample_counts) == 1:
        sample_text = f"{sample_counts[0]:,} matched seeds/class"
    else:
        sample_text = f"{sum(row.n_samples for row in statistics):,} matched seeds total"
    figure.suptitle(
        "Mean RIS coverage vs. initial-noise projection across CFG weights\n"
        f"{len(statistics)} classes, {sample_text}; absolute RGB RIS threshold "
        rf"$\alpha={alpha:g}$; shading: 95% class-bootstrap CI",
        y=1.02,
    )
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.865),
        ncol=len(weights),
        frameon=False,
        fontsize=9,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.84))
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)
    print(f"[figure] {output_stem.with_suffix('.pdf')}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--projection-root", type=Path, default=DEFAULT_PROJECTION_ROOT)
    parser.add_argument("--cfg-root", type=Path, default=DEFAULT_CFG_ROOT)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--overall-table", type=Path, default=DEFAULT_OVERALL_TABLE)
    parser.add_argument("--per-class-table", type=Path, default=DEFAULT_PER_CLASS_TABLE)
    parser.add_argument(
        "--per-class-figures-root",
        type=Path,
        default=DEFAULT_PER_CLASS_FIGURES_ROOT,
    )
    parser.add_argument(
        "--class-grid-output-stem", type=Path, default=DEFAULT_CLASS_GRID_STEM
    )
    parser.add_argument(
        "--center-projections",
        action="store_true",
        help=(
            "bin by u_i^T (x_T - mu_c) / sigma_T instead of "
            "u_i^T x_T / sigma_T"
        ),
    )
    parser.add_argument(
        "--class-grid-only",
        action="store_true",
        help="write only the combined class-by-rank figure",
    )
    parser.add_argument("--weights", type=parse_float_list, default=DEFAULT_WEIGHTS)
    parser.add_argument("--ranks", type=parse_rank_list, default=DEFAULT_RANKS)
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--expected-classes", type=int, default=47)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument(
        "--skip-individual-figures",
        action="store_true",
        help="do not write the separate 1x5 figure for every class",
    )
    parser.add_argument(
        "--skip-class-grid",
        action="store_true",
        help="do not write the combined class-by-rank figure",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if args.expected_classes < 1 or args.bootstrap < 1:
        raise ValueError("expected classes and bootstrap repetitions must be positive")
    statistics = load_class_statistics(
        args.projection_root.resolve(),
        args.cfg_root.resolve(),
        args.weights,
        args.ranks,
        args.alpha,
        args.expected_classes,
        args.center_projections,
    )
    if args.class_grid_only:
        class_grid_output_stem = args.class_grid_output_stem
        if (
            args.center_projections
            and class_grid_output_stem == DEFAULT_CLASS_GRID_STEM
        ):
            class_grid_output_stem = DEFAULT_CENTERED_CLASS_GRID_STEM
        plot_class_grid(
            class_grid_output_stem.resolve(),
            statistics,
            args.weights,
            args.ranks,
            args.alpha,
            args.center_projections,
        )
        return 0
    summary = summarize(statistics, args.bootstrap, args.seed)
    save_tables(
        args.table.resolve(),
        args.overall_table.resolve(),
        statistics,
        args.weights,
        args.ranks,
        args.alpha,
        summary,
    )
    save_per_class_table(
        args.per_class_table.resolve(),
        statistics,
        args.weights,
        args.ranks,
        args.alpha,
    )
    plot_summary(
        args.output_stem.resolve(),
        statistics,
        args.weights,
        args.ranks,
        args.alpha,
        summary,
        args.center_projections,
    )
    if not args.skip_individual_figures:
        plot_individual_classes(
            args.per_class_figures_root.resolve(),
            statistics,
            args.weights,
            args.ranks,
            args.alpha,
            args.center_projections,
        )
    if not args.skip_class_grid:
        plot_class_grid(
            args.class_grid_output_stem.resolve(),
            statistics,
            args.weights,
            args.ranks,
            args.alpha,
            args.center_projections,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
