#!/usr/bin/env python3
"""Plot RIS statistics for covariance eigenvectors u1 through u50."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_projection_ris.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results" / "projection_ris"
DEFAULT_FIGURES_ROOT = SCRIPT_DIR / "results" / "figures" / "projection_ris"
N_PIXELS = 64 * 64
PRIMARY_ALPHA = 0.95
PRIMARY_TAU = 0.20
SIGNED_EDGES = np.asarray(
    [-np.inf, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0,
     0.5, 1.0, 1.5, 2.0, 2.5, 3.0, np.inf],
    dtype=np.float64,
)

COLOR_ALL = "#707070"
COLOR_RIS = "#d62728"
COLOR_COVERAGE = "#1f77b4"
COLOR_REFERENCE = "#333333"
COVERAGE_STRATA_EDGES = np.asarray([0.0, 0.05, 0.10, 0.20, 0.50, 1.0])
COVERAGE_STRATA_LABELS = (
    r"$0\%\leq c<5\%$",
    r"$5\%\leq c<10\%$",
    r"$10\%\leq c<20\%$",
    r"$20\%\leq c<50\%$",
    r"$50\%\leq c\leq100\%$",
)
COVERAGE_STRATA_COLORS = ("#4c78a8", "#59a14f", "#f2cf5b", "#f28e2b", "#e15759")


def finish(
    figure: plt.Figure,
    output_stem: Path,
    tight_rect: tuple[float, float, float, float] | None = None,
) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(rect=tight_rect)
    figure.savefig(output_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)


def load_arrays(
    results_root: Path,
    alpha: float,
    tau: float,
    expected_max_rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths = sorted((results_root / "raw").glob("class_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no raw files under {results_root / 'raw'}")

    expected_ranks = np.arange(1, expected_max_rank + 1, dtype=np.int64)
    z_rows: list[np.ndarray] = []
    coverage_rows: list[np.ndarray] = []
    class_ids: list[int] = []
    samples_per_class: int | None = None

    for path in paths:
        with np.load(path) as data:
            ranks = data["top_ranks"].astype(np.int64)
            if not np.array_equal(ranks, expected_ranks):
                raise ValueError(
                    f"{path} has ranks {ranks.tolist()}, expected 1--{expected_max_rank}"
                )
            alphas = data["alphas"].astype(np.float64)
            alpha_index = int(np.argmin(np.abs(alphas - alpha)))
            if not math.isclose(float(alphas[alpha_index]), alpha, abs_tol=1e-12):
                raise ValueError(f"{path} lacks alpha={alpha}")
            z_values = data["z_top"].astype(np.float32)
            coverage = data["absolute_count"][alpha_index].astype(np.float32) / N_PIXELS
            if samples_per_class is None:
                samples_per_class = int(z_values.shape[0])
            if z_values.shape != (samples_per_class, expected_max_rank):
                raise ValueError(f"unexpected z_top shape {z_values.shape} in {path}")
            if coverage.shape != (samples_per_class,):
                raise ValueError(f"unexpected coverage shape {coverage.shape} in {path}")
            class_ids.append(int(data["class_idx"]))
            z_rows.append(z_values)
            coverage_rows.append(coverage)

    z = np.stack(z_rows, axis=0)
    coverage = np.stack(coverage_rows, axis=0)
    event = coverage >= tau
    print(
        f"[load] classes={len(class_ids)} samples_per_class={samples_per_class} "
        f"ranks={expected_max_rank} severe={event.mean():.6f}",
        flush=True,
    )
    return expected_ranks, z, coverage, event


def summarize_signed_bins(
    z: np.ndarray,
    coverage: np.ndarray,
    event: np.ndarray,
    bootstrap: int,
    seed: int,
) -> dict[str, np.ndarray]:
    n_classes, _, n_ranks = z.shape
    n_bins = SIGNED_EDGES.size - 1
    shape = (n_classes, n_ranks, n_bins)
    class_count = np.zeros(shape, dtype=np.int64)
    class_z_sum = np.zeros(shape, dtype=np.float64)
    class_coverage_sum = np.zeros(shape, dtype=np.float64)
    class_event_sum = np.zeros(shape, dtype=np.float64)

    for class_index in range(n_classes):
        class_coverage = coverage[class_index]
        class_event = event[class_index].astype(np.float64)
        for rank_index in range(n_ranks):
            values = z[class_index, :, rank_index].astype(np.float64)
            indices = np.digitize(values, SIGNED_EDGES[1:-1], right=False)
            class_count[class_index, rank_index] = np.bincount(
                indices, minlength=n_bins
            )
            class_z_sum[class_index, rank_index] = np.bincount(
                indices, weights=values, minlength=n_bins
            )
            class_coverage_sum[class_index, rank_index] = np.bincount(
                indices, weights=class_coverage, minlength=n_bins
            )
            class_event_sum[class_index, rank_index] = np.bincount(
                indices, weights=class_event, minlength=n_bins
            )

    count = class_count.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_z = class_z_sum.sum(axis=0) / count
        mean_coverage = class_coverage_sum.sum(axis=0) / count
        event_rate = class_event_sum.sum(axis=0) / count

    coverage_boot = np.full((bootstrap, n_ranks, n_bins), np.nan, dtype=np.float32)
    event_boot = np.full_like(coverage_boot, np.nan)
    rng = np.random.default_rng(seed)
    for repetition in range(bootstrap):
        sampled = rng.integers(0, n_classes, size=n_classes)
        sampled_count = class_count[sampled].sum(axis=0)
        valid = sampled_count > 0
        coverage_sum = class_coverage_sum[sampled].sum(axis=0)
        event_sum = class_event_sum[sampled].sum(axis=0)
        coverage_boot[repetition, valid] = coverage_sum[valid] / sampled_count[valid]
        event_boot[repetition, valid] = event_sum[valid] / sampled_count[valid]

    return {
        "count": count,
        "mean_z": mean_z,
        "mean_coverage": mean_coverage,
        "mean_coverage_ci_low": np.nanpercentile(coverage_boot, 2.5, axis=0),
        "mean_coverage_ci_high": np.nanpercentile(coverage_boot, 97.5, axis=0),
        "event_rate": event_rate,
        "event_rate_ci_low": np.nanpercentile(event_boot, 2.5, axis=0),
        "event_rate_ci_high": np.nanpercentile(event_boot, 97.5, axis=0),
    }


def save_summary_table(
    results_root: Path,
    ranks: np.ndarray,
    summary: dict[str, np.ndarray],
) -> None:
    rows: list[dict[str, float | int]] = []
    for rank_index, rank in enumerate(ranks):
        for bin_index in range(SIGNED_EDGES.size - 1):
            rows.append(
                {
                    "rank": int(rank),
                    "bin_index": bin_index,
                    "bin_left": float(SIGNED_EDGES[bin_index]),
                    "bin_right": float(SIGNED_EDGES[bin_index + 1]),
                    "n_samples": int(summary["count"][rank_index, bin_index]),
                    "mean_z": float(summary["mean_z"][rank_index, bin_index]),
                    "mean_coverage": float(
                        summary["mean_coverage"][rank_index, bin_index]
                    ),
                    "mean_coverage_ci_low": float(
                        summary["mean_coverage_ci_low"][rank_index, bin_index]
                    ),
                    "mean_coverage_ci_high": float(
                        summary["mean_coverage_ci_high"][rank_index, bin_index]
                    ),
                    "event_rate": float(summary["event_rate"][rank_index, bin_index]),
                    "event_rate_ci_low": float(
                        summary["event_rate_ci_low"][rank_index, bin_index]
                    ),
                    "event_rate_ci_high": float(
                        summary["event_rate_ci_high"][rank_index, bin_index]
                    ),
                }
            )
    table_path = results_root / "tables" / "projection_ris_bin_summary.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table_path, index=False)
    print(f"[table] {table_path}", flush=True)


def plot_rank_groups(
    figures_root: Path,
    ranks: np.ndarray,
    z: np.ndarray,
    event: np.ndarray,
    summary: dict[str, np.ndarray],
    group_size: int,
) -> None:
    histogram_edges = np.linspace(-4.0, 4.0, 65)
    density_x = np.linspace(-4.0, 4.0, 500)
    normal_density = np.exp(-0.5 * density_x**2) / math.sqrt(2.0 * math.pi)
    event_flat = event.reshape(-1)

    for group_start in range(0, len(ranks), group_size):
        group_stop = min(group_start + group_size, len(ranks))
        group_ranks = ranks[group_start:group_stop]
        figure, axes = plt.subplots(
            3,
            len(group_ranks),
            figsize=(3.35 * len(group_ranks), 9.4),
            squeeze=False,
        )

        for column, rank_index in enumerate(range(group_start, group_stop)):
            rank = int(ranks[rank_index])
            values = z[:, :, rank_index].reshape(-1)
            severe_values = values[event_flat]

            axis = axes[0, column]
            axis.hist(
                values,
                bins=histogram_edges,
                density=True,
                color=COLOR_ALL,
                alpha=0.42,
                label="all samples",
            )
            axis.hist(
                severe_values,
                bins=histogram_edges,
                density=True,
                histtype="step",
                linewidth=2.0,
                color=COLOR_RIS,
                label="severe RIS",
            )
            axis.plot(
                density_x,
                normal_density,
                color=COLOR_REFERENCE,
                linestyle="--",
                linewidth=1.2,
            )
            axis.axvline(-2.0, color="0.55", linestyle=":", linewidth=1.0)
            axis.axvline(2.0, color="0.55", linestyle=":", linewidth=1.0)
            axis.set_xlim(-4.0, 4.0)
            axis.set_title(rf"$u_{{{rank}}}$")
            if column == 0:
                axis.set_ylabel("density")
                axis.legend(fontsize=8)

            x = summary["mean_z"][rank_index]
            coverage = summary["mean_coverage"][rank_index]
            coverage_low = summary["mean_coverage_ci_low"][rank_index]
            coverage_high = summary["mean_coverage_ci_high"][rank_index]
            event_rate = summary["event_rate"][rank_index]
            event_low = summary["event_rate_ci_low"][rank_index]
            event_high = summary["event_rate_ci_high"][rank_index]

            axis = axes[1, column]
            axis.fill_between(
                x, coverage_low, coverage_high, color=COLOR_COVERAGE, alpha=0.20
            )
            axis.plot(
                x,
                coverage,
                color=COLOR_COVERAGE,
                marker="o",
                markersize=3,
                linewidth=1.7,
            )
            axis.axvline(-2.0, color="0.55", linestyle=":", linewidth=1.0)
            axis.axvline(2.0, color="0.55", linestyle=":", linewidth=1.0)
            axis.set_xlim(-3.5, 3.5)
            if column == 0:
                axis.set_ylabel("mean RIS coverage")

            axis = axes[2, column]
            axis.fill_between(x, event_low, event_high, color=COLOR_RIS, alpha=0.20)
            axis.plot(
                x,
                event_rate,
                color=COLOR_RIS,
                marker="o",
                markersize=3,
                linewidth=1.7,
            )
            axis.axvline(-2.0, color="0.55", linestyle=":", linewidth=1.0)
            axis.axvline(2.0, color="0.55", linestyle=":", linewidth=1.0)
            axis.set_xlim(-3.5, 3.5)
            axis.set_xlabel(r"$z_i=u_i^\top x_T/\sigma_T$")
            if column == 0:
                axis.set_ylabel(r"$P(\mathrm{coverage}\geq 0.20)$")

        first_rank = int(group_ranks[0])
        last_rank = int(group_ranks[-1])
        figure.suptitle(
            rf"Initial-noise projection and RIS: $u_{{{first_rank}}}$--$u_{{{last_rank}}}$",
            y=1.01,
        )
        finish(
            figure,
            figures_root / f"projection_ris_u{first_rank:02d}_u{last_rank:02d}",
        )


def plot_coverage_strata_density(
    figures_root: Path,
    ranks: np.ndarray,
    z: np.ndarray,
    coverage: np.ndarray,
) -> None:
    """Plot u1--u15 densities after partitioning samples by RIS coverage."""
    if len(ranks) < 15:
        raise ValueError("coverage-strata density plot requires at least 15 ranks")

    coverage_flat = coverage.reshape(-1)
    z_flat = z[:, :, :15].reshape(-1, 15)
    masks = []
    for index, (left, right) in enumerate(
        zip(COVERAGE_STRATA_EDGES[:-1], COVERAGE_STRATA_EDGES[1:], strict=True)
    ):
        if index == len(COVERAGE_STRATA_LABELS) - 1:
            mask = (coverage_flat >= left) & (coverage_flat <= right)
        else:
            mask = (coverage_flat >= left) & (coverage_flat < right)
        masks.append(mask)
    counts = np.asarray([int(mask.sum()) for mask in masks], dtype=np.int64)
    if int(counts.sum()) != coverage_flat.size:
        raise ValueError(
            "coverage strata do not partition all samples: "
            f"assigned={counts.sum()} total={coverage_flat.size}"
        )

    histogram_edges = np.linspace(-4.0, 4.0, 65)
    density_x = np.linspace(-4.0, 4.0, 500)
    normal_density = np.exp(-0.5 * density_x**2) / math.sqrt(2.0 * math.pi)
    figure, axes = plt.subplots(3, 5, figsize=(16.75, 9.4), squeeze=False)

    for rank_index in range(15):
        row, column = divmod(rank_index, 5)
        axis = axes[row, column]
        for mask, label, color, count in zip(
            masks,
            COVERAGE_STRATA_LABELS,
            COVERAGE_STRATA_COLORS,
            counts,
            strict=True,
        ):
            axis.hist(
                z_flat[mask, rank_index],
                bins=histogram_edges,
                density=True,
                histtype="step",
                linewidth=1.8,
                color=color,
                label=rf"{label} ($n={count:,}$)",
            )
        axis.plot(
            density_x,
            normal_density,
            color=COLOR_REFERENCE,
            linestyle="--",
            linewidth=1.1,
            label=r"$\mathcal{N}(0,1)$",
        )
        axis.axvline(-2.0, color="0.65", linestyle=":", linewidth=0.9)
        axis.axvline(2.0, color="0.65", linestyle=":", linewidth=0.9)
        axis.set_xlim(-4.0, 4.0)
        axis.set_title(rf"$u_{{{int(ranks[rank_index])}}}$")
        if column == 0:
            axis.set_ylabel("density")
        if row == 2:
            axis.set_xlabel(r"$z_i=u_i^\top x_T/\sigma_T$")

    count_text = "; ".join(
        f"{left:g}-{right:g}%: n={count:,}"
        for left, right, count in zip(
            100.0 * COVERAGE_STRATA_EDGES[:-1],
            100.0 * COVERAGE_STRATA_EDGES[1:],
            counts,
            strict=True,
        )
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=6,
        fontsize=8,
        frameon=False,
    )
    figure.suptitle(
        "Initial-noise projection density by RIS coverage stratum\n" + count_text,
        y=1.015,
    )
    finish(
        figure,
        figures_root / "projection_density_coverage_strata_u01_u15",
        tight_rect=(0.0, 0.0, 1.0, 0.90),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--figures-root", type=Path, default=DEFAULT_FIGURES_ROOT)
    parser.add_argument("--alpha", type=float, default=PRIMARY_ALPHA)
    parser.add_argument("--tau", type=float, default=PRIMARY_TAU)
    parser.add_argument("--expected-max-rank", type=int, default=50)
    parser.add_argument("--group-size", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument(
        "--coverage-strata-density",
        action="store_true",
        help="write one 3x5 u1-u15 density figure for five RIS-coverage strata",
    )
    parser.add_argument(
        "--strata-density-only",
        action="store_true",
        help="only write the coverage-strata density figure",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.expected_max_rank < 1 or args.group_size < 1 or args.bootstrap < 1:
        raise ValueError("rank, group size, and bootstrap repetitions must be positive")
    ranks, z, coverage, event = load_arrays(
        args.results_root.resolve(),
        args.alpha,
        args.tau,
        args.expected_max_rank,
    )
    if args.coverage_strata_density or args.strata_density_only:
        plot_coverage_strata_density(
            args.figures_root.resolve(),
            ranks,
            z,
            coverage,
        )
        if args.strata_density_only:
            return 0
    summary = summarize_signed_bins(z, coverage, event, args.bootstrap, args.seed)
    save_summary_table(args.results_root.resolve(), ranks, summary)
    plot_rank_groups(
        args.figures_root.resolve(),
        ranks,
        z,
        event,
        summary,
        args.group_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
