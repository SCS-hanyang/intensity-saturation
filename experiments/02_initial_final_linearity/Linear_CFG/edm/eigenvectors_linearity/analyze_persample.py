#!/usr/bin/env python3
"""Per-sample agreement between the linear-Gaussian sample and the real sample.

``analyze_eigen_linearity.py`` reports both distributional and paired
quantities.  The distributional ones -- ``magnitude_ratio``, ``mad_ratio``,
``rms_gen`` -- compare the spread of coefficients across samples and are
invariant to shuffling the seed order, so they cannot say whether a particular
initial noise lands in the same place under both denoisers.  This script drops
them and looks only at the pairing: for seed n, how close is

    a_hat[n] = the coefficient of the linear-Heun sample

to

    a[n]     = the coefficient of the sample the diffusion model produced.

It reads the coefficient dumps written by the main script, so it needs neither
the 1.2 GB covariance files nor a GPU.

Measurements, all per class:

  rank-wise   signed residual percentiles, sign agreement, Spearman rank
              correlation, and the residual as a function of |a| decile

  prefix-wise per-sample relative L2 error and cosine similarity of the
              leading-k coefficient vector, for k in 1..50

  tail        whether the linear sample identifies the samples with the most
              extreme coefficients, which are the ones that drive regional
              intensity saturation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/analyze_persample.py').parent

PREFIXES = (1, 2, 3, 5, 10, 20, 30, 50)
SCATTER_RANKS = (1, 2, 3, 5, 10, 20, 35, 50)
TAIL_QUANTILES = (0.01, 0.05, 0.10)
RESIDUAL_PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
N_MAGNITUDE_DECILES = 10

CLR_GEN = "#1f77b4"
CLR_PRED = "#d62728"
CLR_REF = "#444444"


# ---------------------------------------------------------------------------
# per-class metrics
# ---------------------------------------------------------------------------


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks along axis 0, column by column."""
    order = np.argsort(values, axis=0, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    n = values.shape[0]
    rows = np.arange(n)
    for k in range(values.shape[1]):
        ranks[order[:, k], k] = rows
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    num = np.mean(xc * yc, axis=0)
    den = np.sqrt(np.mean(xc**2, axis=0) * np.mean(yc**2, axis=0))
    return num / np.where(den > 0, den, np.nan)


def rank_wise(coeff_gen: np.ndarray, coeff_pred: np.ndarray) -> Dict[str, np.ndarray]:
    """Paired agreement, one number per eigenmode."""
    residual = coeff_pred - coeff_gen
    scale = np.sqrt(np.mean(coeff_gen**2, axis=0))
    normalised = residual / scale

    out: Dict[str, np.ndarray] = {}
    for pct in RESIDUAL_PERCENTILES:
        out[f"residual_p{pct}"] = np.percentile(normalised, pct, axis=0)
    out["residual_iqr"] = out["residual_p75"] - out["residual_p25"]
    out["residual_mad"] = np.median(np.abs(normalised), axis=0)

    out["sign_agreement"] = np.mean(np.sign(coeff_pred) == np.sign(coeff_gen), axis=0)
    out["spearman"] = _pearson(_rankdata(coeff_pred), _rankdata(coeff_gen))

    # Relative error conditioned on how extreme the real coefficient is.  The
    # samples that matter for saturation sit in the top decile.
    magnitude = np.abs(coeff_gen)
    n_samples, top_k = coeff_gen.shape
    by_decile = np.full((top_k, N_MAGNITUDE_DECILES), np.nan)
    edges = np.linspace(0.0, 1.0, N_MAGNITUDE_DECILES + 1)
    for k in range(top_k):
        cuts = np.quantile(magnitude[:, k], edges)
        cuts[0] -= 1e-12
        idx = np.clip(np.searchsorted(cuts, magnitude[:, k], side="left") - 1, 0, N_MAGNITUDE_DECILES - 1)
        for d in range(N_MAGNITUDE_DECILES):
            sel = idx == d
            if np.any(sel):
                by_decile[k, d] = np.median(
                    np.abs(residual[sel, k]) / np.maximum(magnitude[sel, k], 1e-12)
                )
    out["relerr_by_decile"] = by_decile

    # Does the linear sample pick out the same extreme samples?
    for q in TAIL_QUANTILES:
        count = max(1, int(round(q * n_samples)))
        overlap = np.empty(top_k)
        overlap_signed = np.empty(top_k)
        for k in range(top_k):
            true_set = np.argpartition(-magnitude[:, k], count - 1)[:count]
            pred_set = np.argpartition(-np.abs(coeff_pred[:, k]), count - 1)[:count]
            overlap[k] = len(np.intersect1d(true_set, pred_set)) / count
            true_hi = np.argpartition(-coeff_gen[:, k], count - 1)[:count]
            pred_hi = np.argpartition(-coeff_pred[:, k], count - 1)[:count]
            overlap_signed[k] = len(np.intersect1d(true_hi, pred_hi)) / count
        out[f"tail_overlap_q{int(q * 100):02d}"] = overlap
        out[f"tail_overlap_signed_q{int(q * 100):02d}"] = overlap_signed

    return out


def prefix_wise(coeff_gen: np.ndarray, coeff_pred: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-sample error of the leading-k coefficient vector, summarised over samples."""
    top_k = coeff_gen.shape[1]
    prefixes = [k for k in PREFIXES if k <= top_k]

    rel_err_med, rel_err_p10, rel_err_p90 = [], [], []
    frac_10, frac_25, frac_50 = [], [], []
    cos_med, cos_p10 = [], []

    for k in prefixes:
        gen = coeff_gen[:, :k]
        pred = coeff_pred[:, :k]
        gen_norm = np.linalg.norm(gen, axis=1)
        rel = np.linalg.norm(pred - gen, axis=1) / np.maximum(gen_norm, 1e-12)
        cosine = np.sum(pred * gen, axis=1) / np.maximum(
            np.linalg.norm(pred, axis=1) * gen_norm, 1e-12
        )
        rel_err_med.append(np.median(rel))
        rel_err_p10.append(np.percentile(rel, 10))
        rel_err_p90.append(np.percentile(rel, 90))
        frac_10.append(float((rel < 0.10).mean()))
        frac_25.append(float((rel < 0.25).mean()))
        frac_50.append(float((rel < 0.50).mean()))
        cos_med.append(np.median(cosine))
        cos_p10.append(np.percentile(cosine, 10))

    return {
        "prefix": np.asarray(prefixes, dtype=np.int64),
        "rel_err_median": np.asarray(rel_err_med),
        "rel_err_p10": np.asarray(rel_err_p10),
        "rel_err_p90": np.asarray(rel_err_p90),
        "frac_below_0.10": np.asarray(frac_10),
        "frac_below_0.25": np.asarray(frac_25),
        "frac_below_0.50": np.asarray(frac_50),
        "cosine_median": np.asarray(cos_med),
        "cosine_p10": np.asarray(cos_p10),
    }


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------


def finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[figure] {path}", flush=True)


def band(ax, x, values, color, label, show_classes=False):
    if show_classes:
        for row in values:
            ax.plot(x, row, color=color, alpha=0.08, linewidth=0.6)
    ax.fill_between(
        x, np.nanpercentile(values, 10, axis=0), np.nanpercentile(values, 90, axis=0),
        color=color, alpha=0.18, linewidth=0,
    )
    ax.plot(x, np.nanmean(values, axis=0), color=color, linewidth=2.0, label=label)


def fig_scatter(figures: Path, coeff_gen, coeff_pred, class_idx: int) -> None:
    """The direct per-sample plot: predicted coefficient against the real one."""
    top_k = coeff_gen.shape[1]
    ranks = [r for r in SCATTER_RANKS if r <= top_k]
    n_cols = min(4, len(ranks))
    n_rows = int(np.ceil(len(ranks) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.2 * n_rows), squeeze=False)

    for pos, rank in enumerate(ranks):
        ax = axes[pos // n_cols][pos % n_cols]
        k = rank - 1
        gen = coeff_gen[:, k]
        pred = coeff_pred[:, k]
        ax.hexbin(gen, pred, gridsize=45, cmap="Blues", mincnt=1, linewidths=0)
        lim = float(np.percentile(np.abs(np.concatenate([gen, pred])), 99.8))
        ax.plot([-lim, lim], [-lim, lim], color=CLR_REF, linestyle="--", linewidth=1.2)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(f"rank {rank}")
        ax.set_xlabel(r"$a_i$  (diffusion)")
        ax.set_ylabel(r"$\hat a_i$  (linear)")

    for pos in range(len(ranks), n_rows * n_cols):
        axes[pos // n_cols][pos % n_cols].axis("off")

    fig.suptitle(f"Per-sample: linear vs diffusion coefficient, class {class_idx}", y=1.0)
    finish(fig, figures / "p1_pred_vs_gen_scatter.png")


def fig_residual(figures: Path, stacked: Dict[str, np.ndarray], ranks: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    pairs = [(1, 99, 0.10), (5, 95, 0.16), (25, 75, 0.28)]
    for lo, hi, alpha in pairs:
        axes[0].fill_between(
            ranks,
            np.nanmean(stacked[f"residual_p{lo}"], axis=0),
            np.nanmean(stacked[f"residual_p{hi}"], axis=0),
            color=CLR_PRED, alpha=alpha, linewidth=0, label=f"{lo}-{hi} %",
        )
    axes[0].plot(ranks, np.nanmean(stacked["residual_p50"], axis=0), color=CLR_PRED, linewidth=2.0, label="median")
    axes[0].axhline(0.0, color=CLR_REF, linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("eigenmode rank")
    axes[0].set_ylabel(r"$(\hat a_i - a_i)\,/\,\mathrm{RMS}_n[a_i]$")
    axes[0].set_title("Per-sample residual spread, class mean of each percentile")
    axes[0].legend(fontsize=8)

    band(axes[1], ranks, stacked["residual_mad"], CLR_PRED, "median |residual|", True)
    axes[1].set_xlabel("eigenmode rank")
    axes[1].set_ylabel(r"median $|\hat a_i - a_i|\,/\,\mathrm{RMS}_n[a_i]$")
    axes[1].set_title("Typical per-sample error")
    axes[1].legend(fontsize=8)

    finish(fig, figures / "p2_residual_distribution.png")


def fig_sign_and_rank(figures: Path, stacked: Dict[str, np.ndarray], ranks: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    band(axes[0], ranks, stacked["sign_agreement"], CLR_GEN, "sign agreement", True)
    axes[0].axhline(0.5, color=CLR_REF, linestyle="--", linewidth=1.0, label="chance")
    axes[0].set_ylim(0.4, 1.02)
    axes[0].set_xlabel("eigenmode rank")
    axes[0].set_ylabel("fraction of samples")
    axes[0].set_title("Does the linear sample get the sign right?")

    band(axes[1], ranks, stacked["spearman"], "#2ca02c", "Spearman", True)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_xlabel("eigenmode rank")
    axes[1].set_ylabel(r"$\rho_{\mathrm{Spearman}}$")
    axes[1].set_title("Rank correlation across samples")

    for ax in axes:
        ax.legend(fontsize=8)
    finish(fig, figures / "p3_sign_and_rank.png")


def fig_prefix(figures: Path, prefix_stack: Dict[str, np.ndarray], prefixes: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    axes[0].fill_between(
        prefixes,
        np.nanmean(prefix_stack["rel_err_p10"], axis=0),
        np.nanmean(prefix_stack["rel_err_p90"], axis=0),
        color=CLR_PRED, alpha=0.20, linewidth=0, label="10-90 % of samples",
    )
    axes[0].plot(prefixes, np.nanmean(prefix_stack["rel_err_median"], axis=0), color=CLR_PRED, linewidth=2.0, label="median sample")
    axes[0].set_xlabel("leading k eigenmodes")
    axes[0].set_ylabel(r"$\|\hat a_{1:k} - a_{1:k}\| / \|a_{1:k}\|$")
    axes[0].set_title("Per-sample error of the leading-k coefficient vector")
    axes[0].legend(fontsize=8)

    for key, color, label in [
        ("frac_below_0.10", "#2ca02c", "error < 10 %"),
        ("frac_below_0.25", "#1f77b4", "error < 25 %"),
        ("frac_below_0.50", "#9467bd", "error < 50 %"),
    ]:
        band(axes[1], prefixes, prefix_stack[key], color, label)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_xlabel("leading k eigenmodes")
    axes[1].set_ylabel("fraction of samples")
    axes[1].set_title("How many individual samples the linear denoiser gets right")
    axes[1].legend(fontsize=8)

    finish(fig, figures / "p4_persample_error.png")


def fig_tail(figures: Path, stacked: Dict[str, np.ndarray], ranks: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for q, color in zip(TAIL_QUANTILES, ["#d62728", "#ff7f0e", "#1f77b4"]):
        tag = f"q{int(q * 100):02d}"
        band(axes[0], ranks, stacked[f"tail_overlap_{tag}"], color, f"top {int(q * 100)} % by $|a_i|$")
        band(axes[1], ranks, stacked[f"tail_overlap_signed_{tag}"], color, f"top {int(q * 100)} % by $a_i$")
    for ax, title in zip(axes, ["Extreme-magnitude samples recovered", "Most positive samples recovered"]):
        ax.set_xlabel("eigenmode rank")
        ax.set_ylabel("overlap fraction")
        ax.set_ylim(0.0, 1.02)
        ax.set_title(title)
        ax.legend(fontsize=8)
    finish(fig, figures / "p5_tail_detection.png")


def fig_decile(figures: Path, decile_stack: np.ndarray, ranks: np.ndarray) -> None:
    """Relative error as a function of how extreme the real coefficient is."""
    show = [r for r in (1, 3, 5, 10, 20, 50) if r <= ranks.size]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    deciles = np.arange(1, decile_stack.shape[2] + 1)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(show)))
    for color, rank in zip(colors, show):
        ax.plot(deciles, np.nanmean(decile_stack[:, rank - 1, :], axis=0), color=color, linewidth=1.8, marker="o", markersize=3, label=f"rank {rank}")
    ax.set_xlabel(r"decile of $|a_i|$  (10 = most extreme samples)")
    ax.set_ylabel(r"median $|\hat a_i - a_i| / |a_i|$")
    ax.set_yscale("log")
    ax.set_title("Per-sample relative error against coefficient extremity")
    ax.legend(fontsize=8)
    finish(fig, figures / "p6_error_vs_magnitude.png")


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
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_root = args.results_root.resolve()
    figures = results_root / "figures"
    tables = results_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    files = sorted((results_root / "per_class").glob("class_*_coeffs.npz"))
    if not files:
        raise FileNotFoundError(
            f"no coefficient dumps under {results_root / 'per_class'}; "
            "rerun analyze_eigen_linearity.py without --no-save-coeffs"
        )

    class_ids: List[int] = []
    rank_rows: Dict[str, List[np.ndarray]] = {}
    prefix_rows: Dict[str, List[np.ndarray]] = {}
    decile_rows: List[np.ndarray] = []
    scatter_payload = None

    for path in files:
        class_idx = int(path.name.split("_")[1])
        data = np.load(path)
        coeff_gen = data["coeff_gen"].astype(np.float64)
        coeff_pred = data["coeff_pred"].astype(np.float64)

        rank_metrics = rank_wise(coeff_gen, coeff_pred)
        prefix_metrics = prefix_wise(coeff_gen, coeff_pred)

        decile_rows.append(rank_metrics.pop("relerr_by_decile"))
        for key, value in rank_metrics.items():
            rank_rows.setdefault(key, []).append(value)
        for key, value in prefix_metrics.items():
            if key != "prefix":
                prefix_rows.setdefault(key, []).append(value)
        prefixes = prefix_metrics["prefix"]
        class_ids.append(class_idx)

        if args.scatter_class is None or class_idx == args.scatter_class:
            if scatter_payload is None or class_idx == args.scatter_class:
                scatter_payload = (class_idx, coeff_gen, coeff_pred)
        print(f"[class {class_idx}] done", flush=True)

    stacked = {key: np.stack(rows, axis=0) for key, rows in rank_rows.items()}
    prefix_stack = {key: np.stack(rows, axis=0) for key, rows in prefix_rows.items()}
    decile_stack = np.stack(decile_rows, axis=0)
    top_k = stacked["sign_agreement"].shape[1]
    ranks = np.arange(1, top_k + 1)

    long_rank = {"class_idx": np.repeat(class_ids, top_k), "rank": np.tile(ranks, len(class_ids))}
    for key, value in stacked.items():
        long_rank[key] = value.reshape(-1)
    pd.DataFrame(long_rank).to_csv(tables / "per_sample_rank_metrics.csv", index=False)

    agg_rank = {"rank": ranks}
    for key, value in stacked.items():
        agg_rank[f"{key}_mean"] = np.nanmean(value, axis=0)
        agg_rank[f"{key}_std"] = np.nanstd(value, axis=0)
    pd.DataFrame(agg_rank).to_csv(tables / "per_sample_rank_aggregate.csv", index=False)

    long_prefix = {
        "class_idx": np.repeat(class_ids, prefixes.size),
        "prefix": np.tile(prefixes, len(class_ids)),
    }
    for key, value in prefix_stack.items():
        long_prefix[key] = value.reshape(-1)
    pd.DataFrame(long_prefix).to_csv(tables / "per_sample_prefix_metrics.csv", index=False)

    agg_prefix = {"prefix": prefixes}
    for key, value in prefix_stack.items():
        agg_prefix[f"{key}_mean"] = np.nanmean(value, axis=0)
        agg_prefix[f"{key}_std"] = np.nanstd(value, axis=0)
    pd.DataFrame(agg_prefix).to_csv(tables / "per_sample_prefix_aggregate.csv", index=False)
    print(f"[tables] written under {tables}", flush=True)

    fig_residual(figures, stacked, ranks)
    fig_sign_and_rank(figures, stacked, ranks)
    fig_prefix(figures, prefix_stack, prefixes)
    fig_tail(figures, stacked, ranks)
    fig_decile(figures, decile_stack, ranks)
    if scatter_payload is not None:
        fig_scatter(figures, scatter_payload[1], scatter_payload[2], scatter_payload[0])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
