#!/usr/bin/env python3
"""Is the tail agreement worse than the overall correlation already implies?

The saturation argument is about which individual samples reach an extreme
leading coefficient, so the number that matters is the overlap between the most
extreme samples under the diffusion model and under the linear denoiser.  That
overlap is bounded by how correlated the two coefficients are in the first
place, and a correlation below one costs tail overlap even with no pathology in
the tail at all.

This script computes, for each class and rank, the top-q overlap a jointly
Gaussian pair with the *measured* correlation would produce, and compares it
against the observed overlap.  A ratio near one means the tail behaves the way
the bulk correlation predicts.  A ratio well below one means the residual grows
where the coefficient is extreme, which would undercut the mechanism.

It also reports the excess kurtosis of the per-sample residual, since a
heavy-tailed residual is the mechanism by which the tail could break while the
correlation stays high.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/calibrate_tails.py').parent

TAIL_QUANTILES = (0.01, 0.05, 0.10)
N_REFERENCE = 400_000
CORR_GRID = np.linspace(0.30, 0.9995, 120)
REPORT_RANKS = (1, 2, 3, 5, 10, 20, 35, 50)


def reference_overlap(rng: np.random.Generator) -> Dict[float, np.ndarray]:
    """Top-q overlap for a bivariate normal, tabulated over a grid of correlations."""
    x = rng.standard_normal(N_REFERENCE)
    z = rng.standard_normal(N_REFERENCE)
    table: Dict[float, np.ndarray] = {}
    for q in TAIL_QUANTILES:
        count = int(round(q * N_REFERENCE))
        true_set = np.argpartition(-np.abs(x), count - 1)[:count]
        values = np.empty(CORR_GRID.size)
        for j, r in enumerate(CORR_GRID):
            y = r * x + np.sqrt(max(1.0 - r * r, 0.0)) * z
            pred_set = np.argpartition(-np.abs(y), count - 1)[:count]
            values[j] = np.intersect1d(true_set, pred_set).size / count
        table[q] = values
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-root", type=Path, default=SCRIPT_DIR / "results")
    args = parser.parse_args()

    results_root = args.results_root.resolve()
    tables = results_root / "tables"
    figures = results_root / "figures"

    observed = pd.read_csv(tables / "per_sample_rank_metrics.csv")
    paired = pd.read_csv(tables / "per_class_rank_metrics.csv")[
        ["class_idx", "rank", "r2_pred_to_gen"]
    ]
    merged = observed.merge(paired, on=["class_idx", "rank"], how="left")
    merged["corr_pred_to_gen"] = np.sqrt(merged["r2_pred_to_gen"].clip(lower=0.0))

    rng = np.random.default_rng(0)
    table = reference_overlap(rng)

    for q in TAIL_QUANTILES:
        tag = f"q{int(q * 100):02d}"
        merged[f"reference_{tag}"] = np.interp(
            merged["corr_pred_to_gen"], CORR_GRID, table[q]
        )
        merged[f"ratio_{tag}"] = merged[f"tail_overlap_{tag}"] / merged[f"reference_{tag}"]

    # Heavy-tailed residuals are how the tail could break while the bulk holds.
    kurt: List[np.ndarray] = []
    class_ids: List[int] = []
    for path in sorted((results_root / "per_class").glob("class_*_coeffs.npz")):
        data = np.load(path)
        gen = data["coeff_gen"].astype(np.float64)
        pred = data["coeff_pred"].astype(np.float64)
        residual = pred - gen
        centred = residual - residual.mean(axis=0)
        variance = np.mean(centred**2, axis=0)
        kurt.append(np.mean(centred**4, axis=0) / np.maximum(variance**2, 1e-30) - 3.0)
        class_ids.append(int(path.name.split("_")[1]))
    kurt_stack = np.stack(kurt, axis=0)
    kurt_frame = pd.DataFrame(
        {
            "class_idx": np.repeat(class_ids, kurt_stack.shape[1]),
            "rank": np.tile(np.arange(1, kurt_stack.shape[1] + 1), len(class_ids)),
            "residual_excess_kurtosis": kurt_stack.reshape(-1),
        }
    )
    merged = merged.merge(kurt_frame, on=["class_idx", "rank"], how="left")

    keep = [
        "class_idx", "rank", "corr_pred_to_gen", "residual_excess_kurtosis",
        *[f"{p}_{f'q{int(q*100):02d}'}" for q in TAIL_QUANTILES for p in ("tail_overlap", "reference", "ratio")],
    ]
    merged[keep].to_csv(tables / "tail_calibration.csv", index=False)

    agg = merged.groupby("rank")[
        ["corr_pred_to_gen", "residual_excess_kurtosis"]
        + [f"{p}_{f'q{int(q*100):02d}'}" for q in TAIL_QUANTILES for p in ("tail_overlap", "reference", "ratio")]
    ].mean().reset_index()
    agg.to_csv(tables / "tail_calibration_aggregate.csv", index=False)

    pd.set_option("display.width", 240)
    show = agg[agg["rank"].isin(REPORT_RANKS)]
    cols = ["rank", "corr_pred_to_gen", "tail_overlap_q01", "reference_q01", "ratio_q01",
            "tail_overlap_q10", "reference_q10", "ratio_q10", "residual_excess_kurtosis"]
    print(show[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

    ranks = agg["rank"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for q, color in zip(TAIL_QUANTILES, ["#d62728", "#ff7f0e", "#1f77b4"]):
        tag = f"q{int(q * 100):02d}"
        axes[0].plot(ranks, agg[f"tail_overlap_{tag}"], color=color, linewidth=2.0, label=f"observed, top {int(q*100)} %")
        axes[0].plot(ranks, agg[f"reference_{tag}"], color=color, linewidth=1.4, linestyle="--", label=f"Gaussian reference, top {int(q*100)} %")
        axes[1].plot(ranks, agg[f"ratio_{tag}"], color=color, linewidth=2.0, label=f"top {int(q*100)} %")
    axes[1].axhline(1.0, color="#444444", linestyle="--", linewidth=1.0)
    axes[0].set_ylabel("overlap fraction")
    axes[0].set_title("Extreme-sample overlap against a matched-correlation reference")
    axes[1].set_ylabel("observed / reference")
    axes[1].set_title("Is the tail worse than the correlation implies?")
    for ax in axes:
        ax.set_xlabel("eigenmode rank")
        ax.legend(fontsize=7)
    fig.tight_layout()
    path = figures / "p7_tail_calibration.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[figure] {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
