#!/usr/bin/env python3
"""Aggregate and plot the results of ``analyze_eigen_linearity.py``.

Reads ``results/per_class/class_*_metrics.npz`` and writes tables under
``results/tables`` and figures under ``results/figures``.

Figures come in two families.  The ``m1_*`` figures compare the coefficient
magnitudes of the analytic linear-Heun sample against the real sample.  The
``m2_*`` figures test whether the final coefficient is a linear function of the
initial-noise alignment.  ``spectrum_and_gain`` and ``summary`` give the
spectral context the other two families are read against.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.1/source/edm/eigenvectors_linearity/visualize_eigen_linearity.py').parent

RANK_METRICS = [
    "lambda",
    "gain_heun",
    "gain_ode",
    "gain_rel_diff",
    "mu_proj",
    "rms_gen",
    "rms_pred",
    "rms_gen_over_sqrt_lambda",
    "magnitude_ratio",
    "magnitude_rel_diff",
    "magnitude_abs_diff",
    "mad_ratio",
    "nrmse",
    "bias",
    "bias_over_rms_gen",
    "slope_pred_to_gen",
    "intercept_pred_to_gen",
    "r2_pred_to_gen",
    "mean_gen",
    "mean_pred",
    "slope_q",
    "slope_q_predicted",
    "slope_q_rel_diff",
    "intercept_q",
    "intercept_q_predicted",
    "r2_q",
    "delta_r2_cubic",
]

SCATTER_RANKS = (1, 2, 3, 5, 10, 20, 35, 50)

CLR_GEN = "#1f77b4"
CLR_PRED = "#d62728"
CLR_BAND = "#1f77b4"
CLR_REF = "#444444"


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def load_all(results_root: Path) -> Tuple[List[int], Dict[str, np.ndarray], Dict[int, Dict]]:
    """Return class ids, stacked rank metrics of shape (n_classes, top_k), and raw payloads."""
    files = sorted((results_root / "per_class").glob("class_*_metrics.npz"))
    if not files:
        raise FileNotFoundError(f"no per-class metrics under {results_root / 'per_class'}")

    payloads: Dict[int, Dict] = {}
    class_ids: List[int] = []
    for path in files:
        data = np.load(path)
        class_idx = int(data["class_idx"])
        payloads[class_idx] = {key: data[key] for key in data.files}
        class_ids.append(class_idx)
    class_ids.sort()

    top_k = min(int(payloads[c]["rank"].size) for c in class_ids)
    stacked = {
        name: np.stack([payloads[c][name][:top_k] for c in class_ids], axis=0)
        for name in RANK_METRICS
        if name in payloads[class_ids[0]]
    }
    stacked["rank"] = payloads[class_ids[0]]["rank"][:top_k].astype(np.int64)
    return class_ids, stacked, payloads


def write_tables(results_root: Path, class_ids: Sequence[int], stacked: Dict[str, np.ndarray]) -> None:
    tables = results_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    ranks = stacked["rank"]

    long_rows = {"class_idx": np.repeat(class_ids, ranks.size), "rank": np.tile(ranks, len(class_ids))}
    for name in RANK_METRICS:
        if name in stacked:
            long_rows[name] = stacked[name].reshape(-1)
    pd.DataFrame(long_rows).to_csv(tables / "per_class_rank_metrics.csv", index=False)

    agg = {"rank": ranks}
    for name in RANK_METRICS:
        if name not in stacked:
            continue
        values = stacked[name]
        agg[f"{name}_mean"] = np.nanmean(values, axis=0)
        agg[f"{name}_std"] = np.nanstd(values, axis=0)
        agg[f"{name}_median"] = np.nanmedian(values, axis=0)
        agg[f"{name}_p10"] = np.nanpercentile(values, 10, axis=0)
        agg[f"{name}_p90"] = np.nanpercentile(values, 90, axis=0)
    pd.DataFrame(agg).to_csv(tables / "aggregate_rank_metrics.csv", index=False)

    summaries = []
    for path in sorted((results_root / "per_class").glob("class_*_summary.json")):
        with path.open("r") as handle:
            summaries.append(json.load(handle))
    if summaries:
        pd.DataFrame(summaries).sort_values("class_idx").to_csv(
            tables / "class_summary.csv", index=False
        )


# ---------------------------------------------------------------------------
# plotting helpers
# ---------------------------------------------------------------------------


def band_plot(
    ax: plt.Axes,
    ranks: np.ndarray,
    values: np.ndarray,
    color: str,
    label: str,
    show_classes: bool = False,
) -> None:
    """Class mean with a 10-90 percentile band, optionally over thin per-class lines."""
    if show_classes:
        for row in values:
            ax.plot(ranks, row, color=color, alpha=0.08, linewidth=0.6)
    mean = np.nanmean(values, axis=0)
    low = np.nanpercentile(values, 10, axis=0)
    high = np.nanpercentile(values, 90, axis=0)
    ax.fill_between(ranks, low, high, color=color, alpha=0.18, linewidth=0)
    ax.plot(ranks, mean, color=color, linewidth=2.0, label=label)


def finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[figure] {path}", flush=True)


def heatmap(
    ax: plt.Axes,
    values: np.ndarray,
    class_ids: Sequence[int],
    ranks: np.ndarray,
    title: str,
    cmap: str,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    image = ax.imshow(
        values,
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[ranks[0] - 0.5, ranks[-1] + 0.5, len(class_ids) - 0.5, -0.5],
        interpolation="nearest",
    )
    ax.set_xlabel("eigenmode rank")
    ax.set_ylabel("class")
    ax.set_title(title)
    step = max(1, len(class_ids) // 20)
    ax.set_yticks(range(0, len(class_ids), step))
    ax.set_yticklabels([class_ids[i] for i in range(0, len(class_ids), step)], fontsize=6)
    ax.figure.colorbar(image, ax=ax, fraction=0.035, pad=0.02)


# ---------------------------------------------------------------------------
# aggregate figures
# ---------------------------------------------------------------------------


def fig_m1_magnitude(figures: Path, class_ids, stacked) -> None:
    ranks = stacked["rank"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    band_plot(axes[0], ranks, stacked["rms_gen"], CLR_GEN, "generated sample")
    band_plot(axes[0], ranks, stacked["rms_pred"], CLR_PRED, "linear-Heun prediction")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("eigenmode rank")
    axes[0].set_ylabel(r"$\mathrm{RMS}_n[a_i]$")
    axes[0].set_title("Coefficient magnitude per eigenmode")
    axes[0].legend()

    band_plot(axes[1], ranks, stacked["magnitude_ratio"], CLR_BAND, "measured / predicted", True)
    axes[1].axhline(1.0, color=CLR_REF, linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("eigenmode rank")
    axes[1].set_ylabel(r"$\rho_i$")
    axes[1].set_title("Magnitude ratio (1 = exact agreement)")
    axes[1].legend()

    fig.suptitle("M1: analytic linear-Heun sample vs. real sample", y=1.02)
    finish(fig, figures / "m1_magnitude_vs_rank.png")


def fig_m1_ratio(figures: Path, class_ids, stacked) -> None:
    ranks = stacked["rank"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    band_plot(axes[0], ranks, stacked["magnitude_rel_diff"], CLR_BAND, "relative difference", True)
    axes[0].axhline(0.0, color=CLR_REF, linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("eigenmode rank")
    axes[0].set_ylabel(r"$\rho_i - 1$")
    axes[0].set_title("Relative magnitude difference")

    band_plot(axes[1], ranks, stacked["mad_ratio"], "#2ca02c", "mean-absolute ratio", True)
    axes[1].axhline(1.0, color=CLR_REF, linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("eigenmode rank")
    axes[1].set_ylabel(r"$\mathrm{mean}|a_i| / \mathrm{mean}|\hat a_i|$")
    axes[1].set_title("Mean-absolute magnitude ratio")

    for ax in axes:
        ax.legend()
    finish(fig, figures / "m1_ratio_vs_rank.png")


def fig_m1_nrmse(figures: Path, class_ids, stacked) -> None:
    ranks = stacked["rank"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    band_plot(axes[0], ranks, stacked["nrmse"], CLR_PRED, "paired NRMSE", True)
    axes[0].set_xlabel("eigenmode rank")
    axes[0].set_ylabel(r"$\mathrm{RMS}_n[\hat a_i - a_i]\,/\,\mathrm{RMS}_n[a_i]$")
    axes[0].set_title("Sample-paired prediction error")

    band_plot(axes[1], ranks, stacked["r2_pred_to_gen"], CLR_GEN, r"$R^2(\hat a_i, a_i)$", True)
    axes[1].set_xlabel("eigenmode rank")
    axes[1].set_ylabel(r"$R^2$")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_title("Variance of the real coefficient explained by the prediction")

    for ax in axes:
        ax.legend()
    finish(fig, figures / "m1_nrmse_vs_rank.png")


def fig_m1_nrmse_vs_lambda(figures: Path, class_ids, stacked) -> None:
    mean_lambda = np.nanmean(stacked["lambda"], axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    band_plot(axes[0], mean_lambda, stacked["nrmse"], CLR_PRED, "paired NRMSE", True)
    axes[0].set_xlabel(r"class-mean eigenvalue $\bar{\lambda}_i$")
    axes[0].set_ylabel(r"$\mathrm{RMS}_n[\hat a_i - a_i]\,/\,\mathrm{RMS}_n[a_i]$")
    axes[0].set_title("Sample-paired prediction error")

    band_plot(
        axes[1], mean_lambda, stacked["r2_pred_to_gen"],
        CLR_GEN, r"$R^2(\hat a_i, a_i)$", True,
    )
    axes[1].set_xlabel(r"class-mean eigenvalue $\bar{\lambda}_i$")
    axes[1].set_ylabel(r"$R^2$")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_title("Variance of the real coefficient explained by the prediction")

    for ax in axes:
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.legend()
    finish(fig, figures / "m1_nrmse_vs_lambda.png")


def fig_m1_heatmap(figures: Path, class_ids, stacked) -> None:
    ranks = stacked["rank"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    limit = float(np.nanpercentile(np.abs(stacked["magnitude_rel_diff"]), 98))
    heatmap(
        axes[0], stacked["magnitude_rel_diff"], class_ids, ranks,
        r"magnitude relative difference $\rho_i - 1$", "coolwarm", -limit, limit,
    )
    heatmap(
        axes[1], stacked["nrmse"], class_ids, ranks,
        "paired NRMSE", "viridis", 0.0, float(np.nanpercentile(stacked["nrmse"], 98)),
    )
    finish(fig, figures / "m1_heatmap.png")


def fig_m2_r2(figures: Path, class_ids, stacked) -> None:
    ranks = stacked["rank"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    band_plot(axes[0], ranks, stacked["r2_q"], CLR_GEN, r"$R^2(q_i, a_i)$", True)
    axes[0].set_xlabel("eigenmode rank")
    axes[0].set_ylabel(r"$R^2$")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_title("Final coefficient explained by the initial alignment")

    band_plot(axes[1], ranks, stacked["delta_r2_cubic"], "#9467bd", r"cubic $\Delta R^2$", True)
    axes[1].axhline(0.0, color=CLR_REF, linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("eigenmode rank")
    axes[1].set_ylabel(r"$R^2_{\mathrm{cubic}} - R^2_{\mathrm{linear}}$")
    axes[1].set_title("Curvature not captured by a straight line")

    for ax in axes:
        ax.legend()
    fig.suptitle("M2: initial alignment vs. final coefficient", y=1.02)
    finish(fig, figures / "m2_r2_vs_rank.png")


def fig_m2_slope(figures: Path, class_ids, stacked) -> None:
    ranks = stacked["rank"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    band_plot(axes[0], ranks, stacked["slope_q"], CLR_GEN, "measured slope")
    band_plot(axes[0], ranks, stacked["slope_q_predicted"], CLR_PRED, r"predicted $g_i\sigma_T$")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("eigenmode rank")
    axes[0].set_ylabel("slope")
    axes[0].set_title(r"Regression of $a_i$ on $q_i$")
    axes[0].legend()

    band_plot(axes[1], ranks, stacked["slope_q_rel_diff"], CLR_BAND, "relative difference", True)
    axes[1].axhline(0.0, color=CLR_REF, linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("eigenmode rank")
    axes[1].set_ylabel(r"$\hat\beta_i / (g_i\sigma_T) - 1$")
    axes[1].set_title("Measured slope against the Gaussian prediction")
    axes[1].legend()

    finish(fig, figures / "m2_slope_vs_rank.png")


def fig_m2_heatmap(figures: Path, class_ids, stacked) -> None:
    ranks = stacked["rank"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    heatmap(axes[0], stacked["r2_q"], class_ids, ranks, r"$R^2(q_i, a_i)$", "viridis", 0.0, 1.0)
    limit = float(np.nanpercentile(np.abs(stacked["slope_q_rel_diff"]), 98))
    heatmap(
        axes[1], stacked["slope_q_rel_diff"], class_ids, ranks,
        r"slope relative difference", "coolwarm", -limit, limit,
    )
    finish(fig, figures / "m2_heatmap.png")


def fig_m2_conditional(figures: Path, payloads: Dict[int, Dict], class_ids) -> None:
    """Binned conditional mean of the real coefficient given the alignment."""
    ranks_to_show = [r for r in SCATTER_RANKS if r <= payloads[class_ids[0]]["rank"].size]
    n_cols = min(4, len(ranks_to_show))
    n_rows = int(np.ceil(len(ranks_to_show) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.0 * n_rows), squeeze=False)

    for pos, rank in enumerate(ranks_to_show):
        ax = axes[pos // n_cols][pos % n_cols]
        k = rank - 1
        for class_idx in class_ids:
            data = payloads[class_idx]
            ax.plot(data["bin_centres"][k], data["bin_gen"][k], color=CLR_GEN, alpha=0.10, linewidth=0.7)
            ax.plot(data["bin_centres"][k], data["bin_pred"][k], color=CLR_PRED, alpha=0.10, linewidth=0.7)
        centres = np.nanmean(np.stack([payloads[c]["bin_centres"][k] for c in class_ids]), axis=0)
        gen = np.nanmean(np.stack([payloads[c]["bin_gen"][k] for c in class_ids]), axis=0)
        pred = np.nanmean(np.stack([payloads[c]["bin_pred"][k] for c in class_ids]), axis=0)
        ax.plot(centres, gen, color=CLR_GEN, linewidth=2.0, label="real")
        ax.plot(centres, pred, color=CLR_PRED, linewidth=2.0, linestyle="--", label="linear-Heun")
        ax.set_title(f"rank {rank}")
        ax.set_xlabel(r"$q_i = u_i^\top \epsilon$")
        ax.set_ylabel(r"$\mathbb{E}[a_i \mid q_i]$")
        if pos == 0:
            ax.legend(fontsize=8)

    for pos in range(len(ranks_to_show), n_rows * n_cols):
        axes[pos // n_cols][pos % n_cols].axis("off")

    fig.suptitle("M2: conditional mean of the final coefficient given the initial alignment", y=1.0)
    finish(fig, figures / "m2_conditional_mean.png")


def fig_m2_scatter(figures: Path, results_root: Path, class_idx: int, top_k: int) -> None:
    path = results_root / "per_class" / f"class_{class_idx:03d}_coeffs.npz"
    if not path.is_file():
        print(f"[figure] no coefficients for class {class_idx}, skipping scatter", flush=True)
        return
    data = np.load(path)
    alignment = data["alignment"]
    coeff_gen = data["coeff_gen"]
    coeff_pred = data["coeff_pred"]

    ranks_to_show = [r for r in SCATTER_RANKS if r <= top_k]
    n_cols = min(4, len(ranks_to_show))
    n_rows = int(np.ceil(len(ranks_to_show) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.1 * n_rows), squeeze=False)

    for pos, rank in enumerate(ranks_to_show):
        ax = axes[pos // n_cols][pos % n_cols]
        k = rank - 1
        ax.hexbin(alignment[:, k], coeff_gen[:, k], gridsize=45, cmap="Blues", mincnt=1, linewidths=0)
        order = np.argsort(alignment[:, k])
        ax.plot(
            alignment[order, k], coeff_pred[order, k],
            color=CLR_PRED, linewidth=1.8, label="linear-Heun prediction",
        )
        ax.set_title(f"rank {rank}")
        ax.set_xlabel(r"$q_i = u_i^\top \epsilon$")
        ax.set_ylabel(r"$a_i$")
        if pos == 0:
            ax.legend(fontsize=8)

    for pos in range(len(ranks_to_show), n_rows * n_cols):
        axes[pos // n_cols][pos % n_cols].axis("off")

    fig.suptitle(f"M2: class {class_idx}, initial alignment vs. final coefficient", y=1.0)
    finish(fig, figures / "m2_scatter_ranks.png")


def fig_spectrum(figures: Path, class_ids, stacked) -> None:
    ranks = stacked["rank"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    for row in stacked["lambda"]:
        axes[0].plot(ranks, row, color=CLR_GEN, alpha=0.12, linewidth=0.7)
    axes[0].plot(ranks, np.nanmean(stacked["lambda"], axis=0), color=CLR_GEN, linewidth=2.0, label="class mean")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("eigenmode rank")
    axes[0].set_ylabel(r"$\lambda_i$")
    axes[0].set_title("Class covariance spectrum")
    axes[0].legend()

    band_plot(axes[1], ranks, stacked["gain_heun"], CLR_GEN, "Heun gain $g_i$")
    band_plot(axes[1], ranks, stacked["gain_ode"], CLR_PRED, r"closed-form $\sqrt{\lambda_i/(\lambda_i+\sigma_T^2)}$")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("eigenmode rank")
    axes[1].set_ylabel("gain")
    axes[1].set_title("Per-mode gain of the linear denoiser")
    axes[1].legend(fontsize=8)

    band_plot(axes[2], ranks, stacked["gain_rel_diff"], "#ff7f0e", "Heun / closed-form $-$ 1", True)
    axes[2].axhline(0.0, color=CLR_REF, linestyle="--", linewidth=1.0)
    axes[2].set_xlabel("eigenmode rank")
    axes[2].set_ylabel("relative difference")
    axes[2].set_title("Heun discretisation effect on the gain")
    axes[2].legend(fontsize=8)

    finish(fig, figures / "spectrum_and_gain.png")


def fig_summary(figures: Path, class_ids, stacked) -> None:
    ranks = stacked["rank"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    band_plot(axes[0][0], ranks, stacked["magnitude_ratio"], CLR_BAND, "M1 magnitude ratio")
    axes[0][0].axhline(1.0, color=CLR_REF, linestyle="--", linewidth=1.0)
    axes[0][0].set_ylabel(r"$\rho_i$")
    axes[0][0].set_title("M1: measured / predicted magnitude")

    band_plot(axes[0][1], ranks, stacked["nrmse"], CLR_PRED, "M1 paired NRMSE")
    axes[0][1].set_ylabel("NRMSE")
    axes[0][1].set_title("M1: sample-paired error")

    band_plot(axes[1][0], ranks, stacked["r2_q"], CLR_GEN, r"M2 $R^2$")
    axes[1][0].set_ylim(0.0, 1.02)
    axes[1][0].set_ylabel(r"$R^2$")
    axes[1][0].set_title("M2: alignment explains the final coefficient")

    band_plot(axes[1][1], ranks, stacked["slope_q_rel_diff"], "#9467bd", "M2 slope difference")
    axes[1][1].axhline(0.0, color=CLR_REF, linestyle="--", linewidth=1.0)
    axes[1][1].set_ylabel(r"$\hat\beta_i/(g_i\sigma_T) - 1$")
    axes[1][1].set_title("M2: slope against the Gaussian prediction")

    for ax in axes.ravel():
        ax.set_xlabel("eigenmode rank")
        ax.legend(fontsize=8)

    fig.suptitle(f"Linear-regime coefficient agreement, {len(class_ids)} classes", y=1.0)
    finish(fig, figures / "summary.png")


def fig_per_class(figures: Path, payloads: Dict[int, Dict], class_idx: int) -> None:
    data = payloads[class_idx]
    ranks = data["rank"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    axes[0][0].plot(ranks, data["rms_gen"], color=CLR_GEN, linewidth=1.8, label="real")
    axes[0][0].plot(ranks, data["rms_pred"], color=CLR_PRED, linewidth=1.8, linestyle="--", label="linear-Heun")
    axes[0][0].set_yscale("log")
    axes[0][0].set_ylabel(r"$\mathrm{RMS}_n[a_i]$")
    axes[0][0].set_title("M1: magnitude")

    axes[0][1].plot(ranks, data["magnitude_ratio"], color=CLR_BAND, linewidth=1.8, label="ratio")
    axes[0][1].axhline(1.0, color=CLR_REF, linestyle="--", linewidth=1.0)
    axes[0][1].set_ylabel(r"$\rho_i$")
    axes[0][1].set_title("M1: magnitude ratio")

    axes[0][2].plot(ranks, data["nrmse"], color=CLR_PRED, linewidth=1.8, label="NRMSE")
    axes[0][2].set_ylabel("NRMSE")
    axes[0][2].set_title("M1: paired error")

    axes[1][0].plot(ranks, data["r2_q"], color=CLR_GEN, linewidth=1.8, label=r"$R^2(q_i,a_i)$")
    axes[1][0].set_ylim(0.0, 1.02)
    axes[1][0].set_ylabel(r"$R^2$")
    axes[1][0].set_title("M2: alignment linearity")

    axes[1][1].plot(ranks, data["slope_q"], color=CLR_GEN, linewidth=1.8, label="measured")
    axes[1][1].plot(ranks, data["slope_q_predicted"], color=CLR_PRED, linewidth=1.8, linestyle="--", label="predicted")
    axes[1][1].set_yscale("log")
    axes[1][1].set_ylabel("slope")
    axes[1][1].set_title("M2: regression slope")

    axes[1][2].plot(ranks, data["lambda"], color="#2ca02c", linewidth=1.8, label=r"$\lambda_i$")
    axes[1][2].set_yscale("log")
    axes[1][2].set_ylabel(r"$\lambda_i$")
    axes[1][2].set_title("class spectrum")

    for ax in axes.ravel():
        ax.set_xlabel("eigenmode rank")
        ax.legend(fontsize=8)

    fig.suptitle(f"class {class_idx}", y=1.0)
    finish(fig, figures / "per_class" / f"class_{class_idx:03d}.png")


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--scatter-class", type=int, default=None)
    parser.add_argument("--skip-per-class", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_root = args.results_root.resolve()
    figures = results_root / "figures"

    class_ids, stacked, payloads = load_all(results_root)
    print(f"[load] {len(class_ids)} classes, top_k={stacked['rank'].size}", flush=True)

    write_tables(results_root, class_ids, stacked)
    print(f"[tables] written under {results_root / 'tables'}", flush=True)

    fig_m1_magnitude(figures, class_ids, stacked)
    fig_m1_ratio(figures, class_ids, stacked)
    fig_m1_nrmse(figures, class_ids, stacked)
    fig_m1_nrmse_vs_lambda(figures, class_ids, stacked)
    fig_m1_heatmap(figures, class_ids, stacked)
    fig_m2_r2(figures, class_ids, stacked)
    fig_m2_slope(figures, class_ids, stacked)
    fig_m2_heatmap(figures, class_ids, stacked)
    fig_m2_conditional(figures, payloads, class_ids)
    fig_spectrum(figures, class_ids, stacked)
    fig_summary(figures, class_ids, stacked)

    scatter_class = args.scatter_class if args.scatter_class is not None else class_ids[0]
    fig_m2_scatter(figures, results_root, scatter_class, int(stacked["rank"].size))

    if not args.skip_per_class:
        for class_idx in class_ids:
            fig_per_class(figures, payloads, class_idx)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
