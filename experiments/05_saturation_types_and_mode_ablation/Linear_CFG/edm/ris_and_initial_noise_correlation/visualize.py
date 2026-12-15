#!/usr/bin/env python3
"""Create paper-ready figures for the initial-noise and RIS experiment."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/visualize.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
N_PIXELS = 64 * 64
PRIMARY_ALPHA = 0.95
PRIMARY_TAU = 0.20

COLOR_ALL = "#707070"
COLOR_RIS = "#d62728"
COLOR_COVERAGE = "#1f77b4"
COLOR_EVENT = "#d62728"
COLOR_REFERENCE = "#333333"


def finish(figure: plt.Figure, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)


def load_raw_arrays(
    results_root: Path,
    alpha: float,
    tau: float,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    class_ids: list[int] = []
    seeds: list[np.ndarray] = []
    z_rows: list[np.ndarray] = []
    coverage_rows: list[np.ndarray] = []
    paths = sorted((results_root / "raw").glob("class_*.npz"))
    if len(paths) == 0:
        raise FileNotFoundError(f"no raw files under {results_root / 'raw'}")
    for path in paths:
        with np.load(path) as data:
            alphas = data["alphas"].astype(np.float64)
            alpha_index = int(np.argmin(np.abs(alphas - alpha)))
            if not math.isclose(float(alphas[alpha_index]), alpha, abs_tol=1e-12):
                raise ValueError(f"{path} lacks alpha={alpha}")
            class_ids.append(int(data["class_idx"]))
            seeds.append(data["seed_values"].astype(np.int64))
            z_rows.append(data["z_top"].astype(np.float32))
            coverage_rows.append(
                data["absolute_count"][alpha_index].astype(np.float32) / N_PIXELS
            )
    seed_array = np.stack(seeds, axis=0)
    z = np.stack(z_rows, axis=0)
    coverage = np.stack(coverage_rows, axis=0)
    event = coverage >= tau
    return class_ids, seed_array, z, coverage, event


def plot_main(
    figures: Path,
    z: np.ndarray,
    event: np.ndarray,
    curves: pd.DataFrame,
    tau: float,
    output_name: str = "main_projection_ris",
    coverage_density: np.ndarray | None = None,
    mean_coverage_overlay: bool = False,
    sample_coverage: np.ndarray | None = None,
) -> None:
    n_ranks = z.shape[2]
    if coverage_density is not None and mean_coverage_overlay:
        raise ValueError("choose one overlay type")
    extra_row = int(coverage_density is not None or mean_coverage_overlay)
    figure, all_axes = plt.subplots(3 + extra_row, n_ranks,
                                  figsize=(3.35 * n_ranks, 9.4 + 3 * extra_row), squeeze=False)
    axes = all_axes[extra_row:]
    if coverage_density is not None:
        weights = coverage_density.reshape(-1).astype(np.float64)
        # Include all tails in the histogram so full-domain area is conserved.
        extent = max(4.0, float(np.ceil(np.max(np.abs(z)) * 8) / 8))
        mass_edges = np.arange(-extent, extent + 0.0625, 0.125)
        mass_widths = np.diff(mass_edges)
        for rank_index in range(n_ranks):
            axis = all_axes[0, rank_index]
            values = z[:, :, rank_index].reshape(-1)
            all_mass = np.histogram(values, bins=mass_edges)[0] / (weights.size * mass_widths)
            ris_mass = np.histogram(values, bins=mass_edges, weights=weights)[0] / (weights.size * mass_widths)
            area = np.sum(ris_mass * mass_widths)
            np.testing.assert_allclose(area, weights.mean(), rtol=0, atol=1e-12)
            if area <= 0:
                raise ValueError("coverage-weighted density requires positive total coverage")
            ris_mass = ris_mass / weights.mean()
            np.testing.assert_allclose(np.sum(ris_mass * mass_widths), 1.0, atol=1e-12)
            axis.stairs(all_mass, mass_edges, fill=True, color=COLOR_ALL, alpha=0.42,
                        label="all samples")
            axis.stairs(ris_mass, mass_edges, fill=True, color=COLOR_COVERAGE, alpha=0.45)
            axis.stairs(ris_mass, mass_edges, color=COLOR_COVERAGE, linewidth=1.7,
                        label="coverage-weighted (area = 1)")
            reference_x = np.linspace(-extent, extent, 600)
            axis.plot(reference_x, np.exp(-0.5 * reference_x**2) / np.sqrt(2 * np.pi),
                      color=COLOR_REFERENCE, linestyle="--", linewidth=1.2)
            axis.set_xlim(-extent, extent)
            axis.set_ylim(0, 0.43)
            axis.set_title(rf"$u_{{{rank_index + 1}}}$")
            axis.set_xlabel(r"$z_i=u_i^\top x_T/\sigma_T$")
            axis.text(0.5, 0.92, "Both areas = 1",
                      transform=axis.transAxes, ha="center", fontsize=8)
            if rank_index == 0:
                axis.set_ylabel("coverage-weighted density")
                axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.24))
            print(f"[coverage density] u{rank_index + 1}: area={area:.12f}")
    histogram_edges = np.linspace(-4.0, 4.0, 65)
    density_x = np.linspace(-4.0, 4.0, 500)
    normal_density = np.exp(-0.5 * density_x**2) / math.sqrt(2.0 * math.pi)

    if mean_coverage_overlay:
        if sample_coverage is None:
            raise ValueError("sample_coverage is required for conditional-mean histograms")
        weights = sample_coverage.reshape(-1).astype(np.float64)
        overall_mean = float(weights.mean())
        extent = 4.0
        overlay_edges = histogram_edges
        rank_histograms = []
        for rank_index in range(n_ranks):
            values = z[:, :, rank_index].reshape(-1)
            counts = np.histogram(values, bins=overlay_edges)[0]
            sums = np.histogram(values, bins=overlay_edges, weights=weights)[0]
            means = np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0)
            visible = (values >= -extent) & (values <= extent)
            np.testing.assert_allclose(np.nansum(means * counts), weights[visible].sum(), atol=1e-10)
            rank_histograms.append((overlay_edges, means))
            print(f"[mean histogram] u{rank_index + 1}: 64 equal-width bins, min count={counts.min()}")
        for rank_index in range(n_ranks):
            axis = all_axes[0, rank_index]
            values = z[:, :, rank_index].reshape(-1)
            density = np.histogram(values, bins=overlay_edges)[0] / (values.size * np.diff(overlay_edges))
            axis.stairs(density, overlay_edges, fill=True, color=COLOR_ALL,
                        alpha=0.35, label="all samples")
            axis.plot(density_x, normal_density, color=COLOR_REFERENCE,
                      linestyle="--", linewidth=1.2, label=r"$\mathcal{N}(0,1)$")
            axis.set_xlim(-3.5, 3.5)
            axis.set_xticks([-3, -2, -1, 0, 1, 2, 3])
            for threshold in (-2, 2):
                axis.axvline(threshold, color="0.55", linestyle=":", linewidth=1)
            axis.set_ylim(0, 0.43)
            axis.set_title(rf"$u_{{{rank_index + 1}}}$")
            axis.set_xlabel(r"$z_1$")
            axis.set_ylabel("density")
            right = axis.twinx()
            edges, means = rank_histograms[rank_index]
            right.stairs(means, edges, baseline=None, color=COLOR_RIS, linewidth=1.7, label=r"$m_i(z)$")
            right.axhline(overall_mean, color=COLOR_RIS, linestyle="--", linewidth=1.1,
                          label=f"mean = {overall_mean:.5f}")
            right.set_ylim(0, 0.8)
            right.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
            right.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:g}"))
            right.tick_params(axis="y", colors=COLOR_RIS)
            right.spines["right"].set_color(COLOR_RIS)
            if rank_index == 0:
                handles, labels = axis.get_legend_handles_labels()
                extra_handles, extra_labels = right.get_legend_handles_labels()
                axis.legend(handles + extra_handles, labels + extra_labels,
                            fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.24), ncol=2)

    for rank_index in range(n_ranks):
        rank = rank_index + 1
        values = z[:, :, rank_index].reshape(-1)
        severe_values = values[event.reshape(-1)]
        axis = axes[0, rank_index]
        axis.hist(
            values,
            bins=histogram_edges,
            density=True,
            color=COLOR_ALL,
            alpha=0.42,
            label="all samples",
        )
        if severe_values.size:
            axis.hist(
                severe_values,
                bins=histogram_edges,
                density=True,
                histtype="step",
                linewidth=2.0,
                color=COLOR_RIS,
                label="severe RIS",
            )
        axis.plot(density_x, normal_density, color=COLOR_REFERENCE, linestyle="--", linewidth=1.2)
        axis.axvline(-2.0, color="0.55", linestyle=":", linewidth=1.0)
        axis.axvline(2.0, color="0.55", linestyle=":", linewidth=1.0)
        axis.set_xlim(-4.0, 4.0)
        axis.set_title(rf"$u_{{{rank}}}$")
        if rank_index == 0:
            axis.set_ylabel("density")
            axis.legend(fontsize=8)

        subset = curves[curves["rank"] == rank].sort_values("bin_index")
        x = subset["mean_z"].to_numpy()
        coverage = subset["mean_coverage"].to_numpy()
        coverage_low = subset["mean_coverage_ci_low"].to_numpy()
        coverage_high = subset["mean_coverage_ci_high"].to_numpy()
        event_rate = subset["event_rate"].to_numpy()
        event_low = subset["event_rate_ci_low"].to_numpy()
        event_high = subset["event_rate_ci_high"].to_numpy()

        axis = axes[1, rank_index]
        axis.fill_between(x, coverage_low, coverage_high, color=COLOR_COVERAGE, alpha=0.20)
        axis.plot(x, coverage, color=COLOR_COVERAGE, marker="o", markersize=3, linewidth=1.7)
        axis.axvline(-2.0, color="0.55", linestyle=":", linewidth=1.0)
        axis.axvline(2.0, color="0.55", linestyle=":", linewidth=1.0)
        axis.set_xlim(-3.5, 3.5)
        if rank_index == 0:
            axis.set_ylabel("mean RIS coverage")

        axis = axes[2, rank_index]
        axis.fill_between(x, event_low, event_high, color=COLOR_EVENT, alpha=0.20)
        axis.plot(x, event_rate, color=COLOR_EVENT, marker="o", markersize=3, linewidth=1.7)
        axis.axvline(-2.0, color="0.55", linestyle=":", linewidth=1.0)
        axis.axvline(2.0, color="0.55", linestyle=":", linewidth=1.0)
        axis.set_xlim(-3.5, 3.5)
        axis.set_xlabel(r"$z_i=u_i^\top x_T/\sigma_T$")
        if rank_index == 0:
            axis.set_ylabel(rf"$P(\mathrm{{coverage}}\geq {tau:g})$")

    figure.suptitle(
        f"Initial-noise projection and regional intensity saturation "
        f"(severe RIS: coverage >= {tau:.0%})",
        y=1.01,
    )
    finish(figure, figures / output_name)


def parse_tau_list(value: str) -> tuple[float, ...]:
    taus = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not taus:
        raise argparse.ArgumentTypeError("at least one threshold is required")
    if any(tau < 0.0 or tau > 1.0 for tau in taus):
        raise argparse.ArgumentTypeError("thresholds must lie in [0, 1]")
    return taus


def threshold_output_name(tau: float) -> str:
    percent = 100.0 * tau
    label = f"{percent:g}".replace(".", "p")
    return f"main_projection_ris_tau{label}pct"


def plot_z1_center_severe_projections(
    figures: Path,
    z: np.ndarray,
    event: np.ndarray,
) -> None:
    """Compare all severe samples with the subset having a central z1 projection."""
    z1_center = np.abs(z[:, :, 0]) <= 1.0
    selected = z1_center & event
    if not np.any(selected):
        raise ValueError("no severe-RIS samples found with |z1| <= 1")

    figure, axes = plt.subplots(2, 4, figsize=(14.0, 7.2), squeeze=False)
    histogram_edges = np.linspace(-4.0, 4.0, 65)
    density_x = np.linspace(-4.0, 4.0, 500)
    normal_density = np.exp(-0.5 * density_x**2) / math.sqrt(2.0 * math.pi)
    stratum_edges = np.asarray([-np.inf, -2.0, -1.0, 1.0, 2.0, np.inf])
    stratum_labels = (r"$<-2$", r"$[-2,-1)$", r"$[-1,1]$", r"$(1,2]$", r"$>2$")
    positions = np.arange(len(stratum_labels))
    bar_width = 0.38

    for column, rank_index in enumerate(range(1, 5)):
        all_severe_values = z[:, :, rank_index][event]
        subset_values = z[:, :, rank_index][selected]

        axis = axes[0, column]
        axis.hist(
            all_severe_values,
            bins=histogram_edges,
            density=True,
            color=COLOR_ALL,
            alpha=0.35,
            label="all severe RIS",
        )
        axis.hist(
            subset_values,
            bins=histogram_edges,
            density=True,
            histtype="step",
            linewidth=2.0,
            color=COLOR_RIS,
            label=r"severe RIS with $|z_1|\leq1$",
        )
        axis.plot(
            density_x,
            normal_density,
            color=COLOR_REFERENCE,
            linestyle="--",
            linewidth=1.1,
            label=r"$\mathcal{N}(0,1)$",
        )
        for threshold in (-2.0, -1.0, 1.0, 2.0):
            axis.axvline(threshold, color="0.62", linestyle=":", linewidth=0.9)
        axis.set_xlim(-4.0, 4.0)
        axis.set_title(rf"$u_{{{rank_index + 1}}}$")
        axis.set_xlabel(rf"$z_{{{rank_index + 1}}}$")
        if column == 0:
            axis.set_ylabel("density")
            axis.legend(fontsize=7)

        all_severe_counts, _ = np.histogram(all_severe_values, bins=stratum_edges)
        subset_counts, _ = np.histogram(subset_values, bins=stratum_edges)
        all_severe_fraction = all_severe_counts / all_severe_counts.sum()
        subset_fraction = subset_counts / subset_counts.sum()

        axis = axes[1, column]
        axis.bar(
            positions - bar_width / 2,
            all_severe_fraction,
            width=bar_width,
            color=COLOR_ALL,
            alpha=0.55,
            label="all severe RIS",
        )
        axis.bar(
            positions + bar_width / 2,
            subset_fraction,
            width=bar_width,
            color=COLOR_RIS,
            alpha=0.82,
            label=r"severe RIS with $|z_1|\leq1$",
        )
        axis.set_xticks(positions, stratum_labels, rotation=20)
        axis.set_ylim(0.0, 0.75)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(axis="y", alpha=0.18)
        axis.set_xlabel(rf"$z_{{{rank_index + 1}}}$ stratum")
        if column == 0:
            axis.set_ylabel("fraction of samples")
            axis.legend(fontsize=7)

    all_severe_count = int(event.sum())
    subset_count = int(selected.sum())
    subset_fraction = subset_count / all_severe_count
    figure.suptitle(
        "Other projections: all severe RIS vs. central-$z_1$ subset\n"
        rf"all severe RIS: $n={all_severe_count:,}$; $|z_1|\leq1$ subset: "
        rf"$n={subset_count:,}$ ({subset_fraction:.2%} of severe)",
        y=1.03,
    )
    finish(figure, figures / "z1_center_severe_other_projections")


def plot_tail_summary(results_root: Path, figures: Path) -> None:
    table = pd.read_csv(results_root / "tables" / "top5_tail_summary.csv")
    ranks = sorted(table["rank"].unique())
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    colors = plt.cm.viridis(np.linspace(0.08, 0.9, len(ranks)))
    for color, rank in zip(colors, ranks, strict=True):
        subset = table[table["rank"] == rank].sort_values("threshold")
        threshold = subset["threshold"].to_numpy()
        ratio = subset["risk_ratio"].to_numpy()
        low = subset["risk_ratio_ci_low"].to_numpy()
        high = subset["risk_ratio_ci_high"].to_numpy()
        axes[0].fill_between(threshold, low, high, color=color, alpha=0.12)
        axes[0].plot(threshold, ratio, color=color, marker="o", label=rf"$u_{{{rank}}}$")
        axes[1].plot(
            threshold,
            subset["tail_recall"],
            color=color,
            marker="o",
            label=rf"$u_{{{rank}}}$",
        )

    axes[0].axhline(1.0, color=COLOR_REFERENCE, linestyle="--", linewidth=1.0)
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"tail threshold $|z_i|>t$")
    axes[0].set_ylabel("severe-event risk ratio")
    axes[0].set_title(r"Tail risk relative to $|z_i|\leq1$")
    axes[1].set_xlabel(r"tail threshold $|z_i|>t$")
    axes[1].set_ylabel(r"$P(|z_i|>t\mid\mathrm{severe\ RIS})$")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Fraction of severe events contained in each tail")
    for axis in axes:
        axis.grid(alpha=0.18)
        axis.legend(fontsize=8)
    finish(figure, figures / "tail_enrichment_top5")


def plot_combined(results_root: Path, figures: Path) -> None:
    bins = pd.read_csv(results_root / "tables" / "combined_bins_summary.csv")
    tail = pd.read_csv(results_root / "tables" / "combined_tail_summary.csv")
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    labels = {"top5_max": r"$\max_{i\leq5}|z_i|$", "top5_l2": r"$\|z_{1:5}\|_2$"}
    colors = {"top5_max": "#9467bd", "top5_l2": "#2ca02c"}

    for column, name in enumerate(("top5_max", "top5_l2")):
        subset = bins[bins["score"] == name].sort_values("bin_index")
        x = subset["mean_score"].to_numpy()
        axes[0, column].plot(
            x,
            subset["mean_coverage"],
            color=colors[name],
            marker="o",
            linewidth=2.0,
        )
        axes[0, column].set_xlabel(labels[name])
        axes[0, column].set_ylabel("mean RIS coverage")
        axes[0, column].set_title(f"Coverage against {labels[name]}")

        tail_subset = tail[tail["score"] == name].sort_values("threshold")
        threshold = tail_subset["threshold"].to_numpy()
        ratio = tail_subset["risk_ratio"].to_numpy()
        low = tail_subset["risk_ratio_ci_low"].to_numpy()
        high = tail_subset["risk_ratio_ci_high"].to_numpy()
        axes[1, column].fill_between(threshold, low, high, color=colors[name], alpha=0.18)
        axes[1, column].plot(threshold, ratio, color=colors[name], marker="o", linewidth=2.0)
        axes[1, column].axhline(1.0, color=COLOR_REFERENCE, linestyle="--", linewidth=1.0)
        axes[1, column].set_yscale("log")
        axes[1, column].set_xlabel("tail threshold")
        axes[1, column].set_ylabel("severe-event risk ratio")
        axes[1, column].set_title(f"Tail enrichment for {labels[name]}")

    for axis in axes.reshape(-1):
        axis.grid(alpha=0.18)
    finish(figure, figures / "combined_top5_scores")


def plot_controls(results_root: Path, figures: Path) -> None:
    summary = pd.read_csv(results_root / "tables" / "direction_summary.csv")
    permutation = pd.read_csv(results_root / "tables" / "seed_permutation_summary.csv")
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    palette = {"top": "#d62728", "lower": "#1f77b4", "random": "#7f7f7f"}
    offsets = {"top": -0.18, "lower": 0.0, "random": 0.18}
    for direction_set in ("top", "lower", "random"):
        subset = summary[summary["direction_set"] == direction_set].sort_values("rank")
        x = np.arange(len(subset)) + 1 + offsets[direction_set]
        y = subset["spearman_abs_coverage_mean"].to_numpy()
        low = subset["spearman_abs_coverage_ci_low"].to_numpy()
        high = subset["spearman_abs_coverage_ci_high"].to_numpy()
        axes[0].errorbar(
            x,
            y,
            yerr=np.vstack([y - low, high - y]),
            color=palette[direction_set],
            marker="o",
            capsize=2,
            linewidth=1.2,
            label=direction_set,
        )
    axes[0].axhline(0.0, color=COLOR_REFERENCE, linestyle="--", linewidth=1.0)
    axes[0].set_xticks(range(1, 6))
    axes[0].set_xlabel("direction within each control set")
    axes[0].set_ylabel(r"Spearman$(|z|,\mathrm{coverage})$")
    axes[0].set_title("Top, lower-rank, and random directions")
    axes[0].legend()

    ranks = permutation["rank"].to_numpy()
    observed = permutation["observed_spearman_mean"].to_numpy()
    permuted = permutation["permuted_spearman_mean_mean"].to_numpy()
    axes[1].plot(ranks, observed, color=COLOR_RIS, marker="o", label="paired seeds")
    axes[1].plot(ranks, permuted, color=COLOR_ALL, marker="o", label="permuted seeds")
    axes[1].axhline(0.0, color=COLOR_REFERENCE, linestyle="--", linewidth=1.0)
    axes[1].set_xticks(ranks)
    axes[1].set_xlabel("top eigenvector rank")
    axes[1].set_ylabel(r"Spearman$(|z|,\mathrm{coverage})$")
    axes[1].set_title("Seed-pairing control")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.18)
    finish(figure, figures / "specificity_controls")


def representative_candidates(
    class_ids: Sequence[int],
    seeds: np.ndarray,
    z: np.ndarray,
    coverage: np.ndarray,
    event: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    strata = (
        ("negative tail", -2.5, lambda values: values < -2.0),
        ("center", 0.0, lambda values: np.abs(values) <= 0.5),
        ("positive tail", 2.5, lambda values: values > 2.0),
    )
    for rank_index in range(z.shape[2]):
        values = z[:, :, rank_index]
        for label, target, selector in strata:
            eligible = selector(values) & event
            class_position, seed_position = np.nonzero(eligible)
            used_severe = True
            if class_position.size == 0:
                eligible = selector(values)
                class_position, seed_position = np.nonzero(eligible)
                used_severe = False
            if class_position.size == 0:
                continue
            selected_coverage = coverage[class_position, seed_position]
            selected_z = values[class_position, seed_position]
            median_coverage = float(np.median(selected_coverage))
            score = np.abs(selected_z - target) + np.abs(selected_coverage - median_coverage)
            chosen = int(np.argmin(score))
            class_slot = int(class_position[chosen])
            seed_slot = int(seed_position[chosen])
            rows.append(
                {
                    "rank": rank_index + 1,
                    "stratum": label,
                    "class_idx": int(class_ids[class_slot]),
                    "seed": int(seeds[class_slot, seed_slot]),
                    "sample_index": seed_slot,
                    "z": float(values[class_slot, seed_slot]),
                    "coverage": float(coverage[class_slot, seed_slot]),
                    "severe": bool(event[class_slot, seed_slot]),
                    "selection_used_severe_pool": used_severe,
                }
            )
    return pd.DataFrame(rows)


def plot_representatives(
    data_root: Path,
    figures: Path,
    table_path: Path,
    candidates: pd.DataFrame,
    alpha: float,
) -> None:
    candidates.to_csv(table_path, index=False)
    figure, axes = plt.subplots(5, 6, figsize=(16.0, 13.5), squeeze=False)
    strata = ("negative tail", "center", "positive tail")
    for row, rank in enumerate(range(1, 6)):
        for stratum_index, stratum in enumerate(strata):
            subset = candidates[(candidates["rank"] == rank) & (candidates["stratum"] == stratum)]
            image_axis = axes[row, 2 * stratum_index]
            mask_axis = axes[row, 2 * stratum_index + 1]
            if len(subset) == 0:
                image_axis.axis("off")
                mask_axis.axis("off")
                continue
            item = subset.iloc[0]
            class_idx = int(item["class_idx"])
            sample_index = int(item["sample_index"])
            final_path = (
                data_root
                / f"class_{class_idx}"
                / "cfg_samples"
                / "cfg"
                / "w1"
                / "final.npy"
            )
            array = np.load(final_path, mmap_mode="r")
            image = np.asarray(array[sample_index], dtype=np.float32)
            mask = np.all(np.abs(image) > alpha, axis=0)
            display = np.clip((image.transpose(1, 2, 0) + 1.0) / 2.0, 0.0, 1.0)
            image_axis.imshow(display)
            mask_axis.imshow(mask, cmap="Reds", vmin=0, vmax=1)
            image_axis.set_title(
                f"class {class_idx}, seed {int(item['seed'])}\n"
                f"z={item['z']:.2f}, area={item['coverage']:.2%}",
                fontsize=8,
            )
            mask_axis.set_title("RIS mask", fontsize=8)
            for axis in (image_axis, mask_axis):
                axis.set_xticks([])
                axis.set_yticks([])
        axes[row, 0].set_ylabel(rf"$u_{{{rank}}}$", fontsize=11)
    for column, stratum in enumerate(strata):
        axes[0, 2 * column].text(
            0.5,
            1.34,
            stratum,
            transform=axes[0, 2 * column].transAxes,
            ha="center",
            fontsize=11,
        )
    figure.suptitle("Deterministically selected projection strata and RIS masks", y=1.02)
    finish(figure, figures / "representative_projection_strata")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--alpha", type=float, default=PRIMARY_ALPHA)
    parser.add_argument("--tau", type=float, default=PRIMARY_TAU)
    parser.add_argument(
        "--main-taus",
        type=parse_tau_list,
        help=(
            "comma-separated severe-RIS coverage thresholds; when set, regenerate "
            "the main u1-u5 figure and its two-way bootstrap intervals for each threshold"
        ),
    )
    parser.add_argument("--main-two-way-bootstrap", type=int, default=500)
    parser.add_argument(
        "--main-only",
        action="store_true",
        help="only write the main threshold figures (requires --main-taus)",
    )
    parser.add_argument("--skip-representatives", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_root = args.results_root.resolve()
    figures = results_root / "figures"
    tables = results_root / "tables"
    class_ids, seeds, z, coverage, event = load_raw_arrays(
        results_root, args.alpha, args.tau
    )
    if args.main_taus is not None:
        from aggregate import load_all, two_way_bootstrap

        for tau in args.main_taus:
            print(
                f"[main] tau={tau:g} two_way_bootstrap={args.main_two_way_bootstrap}",
                flush=True,
            )
            payloads = load_all(results_root, args.alpha, tau, "absolute")
            curves, _, _ = two_way_bootstrap(
                payloads,
                args.main_two_way_bootstrap,
                20260829,
            )
            threshold_event = coverage >= tau
            plot_main(
                figures,
                z,
                threshold_event,
                curves,
                tau,
                threshold_output_name(tau),
            )
        if args.main_only:
            print(f"[done] figures={figures}", flush=True)
            return 0
    elif args.main_only:
        raise ValueError("--main-only requires --main-taus")
    else:
        curves = pd.read_csv(results_root / "tables" / "signed_bins_two_way.csv")
        plot_main(figures, z, event, curves, args.tau)
    plot_z1_center_severe_projections(figures, z, event)
    plot_tail_summary(results_root, figures)
    plot_combined(results_root, figures)
    plot_controls(results_root, figures)
    if not args.skip_representatives:
        candidates = representative_candidates(class_ids, seeds, z, coverage, event)
        plot_representatives(
            args.data_root.resolve(),
            figures,
            tables / "representative_samples.csv",
            candidates,
            args.alpha,
        )
    print(f"[done] figures={figures}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
