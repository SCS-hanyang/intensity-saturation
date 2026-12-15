#!/usr/bin/env python3
"""Does centring on the empirical sample mean instead of ``mean.pt`` reduce the error?

``mean.pt`` was estimated from an earlier generated set and sits a few percent
away from the empirical mean of the samples analysed here.  The mean enters the
comparison twice, once when centring the real sample and once in the constant
term of the linear prediction, so the residual depends on it only through

    residual = a_hat - a = g_i * sigma_T * q_i - u_i^T x_gen + (1 - g_i) u_i^T mu

which is a rank-wise constant.  Changing the mean therefore cannot change any
correlation-based quantity, and can only move the residual up or down as a
block.  This script measures how much of the observed error that block accounts
for.

Four centrings, all sharing the same eigenbasis:

  A  mean.pt, as used in the main analysis
  B  the empirical mean of the w=1 samples for this class
  C  the per-rank intercept that minimises the residual, a lower bound on what
     any choice of mean can achieve
  D  the per-rank intercept and slope that minimise the residual, which also
     drops the Gaussian gain and is reported only as a reference floor

Writes ``tables/mean_choice_comparison.csv`` and a rank-wise summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/compare_mean_choice.py').parent
PREFIXES = (1, 3, 5, 10, 50)
REPORT_RANKS = (1, 2, 3, 5, 10, 20, 50)


def metrics_for(coeff_gen: np.ndarray, coeff_pred: np.ndarray) -> Dict[str, np.ndarray]:
    residual = coeff_pred - coeff_gen
    scale = np.sqrt(np.mean(coeff_gen**2, axis=0))
    return {
        "rms_gen": scale,
        "bias_over_rms": residual.mean(axis=0) / scale,
        "nrmse": np.sqrt(np.mean(residual**2, axis=0)) / scale,
        "median_abs_over_rms": np.median(np.abs(residual), axis=0) / scale,
        "sign_agreement": np.mean(np.sign(coeff_pred) == np.sign(coeff_gen), axis=0),
    }


def prefix_error(coeff_gen: np.ndarray, coeff_pred: np.ndarray) -> Dict[int, float]:
    out = {}
    for k in PREFIXES:
        gen = coeff_gen[:, :k]
        rel = np.linalg.norm(coeff_pred[:, :k] - gen, axis=1) / np.maximum(
            np.linalg.norm(gen, axis=1), 1e-12
        )
        out[k] = float(np.median(rel))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-root", type=Path, default=SCRIPT_DIR / "results")
    args = parser.parse_args()

    results_root = args.results_root.resolve()
    per_class = results_root / "per_class"
    tables = results_root / "tables"

    rows: List[Dict] = []
    prefix_rows: List[Dict] = []

    for coeff_path in sorted(per_class.glob("class_*_coeffs.npz")):
        class_idx = int(coeff_path.name.split("_")[1])
        metrics_path = per_class / f"class_{class_idx:03d}_metrics.npz"
        gain = np.load(metrics_path)["gain_heun"]

        data = np.load(coeff_path)
        gen = data["coeff_gen"].astype(np.float64)
        pred = data["coeff_pred"].astype(np.float64)

        # a_i has mean u_i^T (empirical mean - mean.pt) by construction, so the
        # projected discrepancy between the two means is just its column mean.
        delta = gen.mean(axis=0)

        variants = {
            "A_mean_pt": (gen, pred),
            "B_empirical_mean": (gen - delta, pred - gain * delta),
        }

        # Optimal intercept: shift the prediction so the residual is centred.
        shift = (pred - gen).mean(axis=0)
        variants["C_optimal_intercept"] = (gen, pred - shift)

        # Optimal intercept and slope, i.e. the best affine rescaling of the
        # prediction.  No longer the Gaussian gain; a floor, not a candidate.
        gc = gen - gen.mean(axis=0)
        pc = pred - pred.mean(axis=0)
        beta = np.sum(pc * gc, axis=0) / np.maximum(np.sum(pc**2, axis=0), 1e-30)
        variants["D_optimal_affine"] = (gen, gen.mean(axis=0) + beta * pc)

        for name, (g, p) in variants.items():
            m = metrics_for(g, p)
            for k in range(g.shape[1]):
                rows.append(
                    {
                        "class_idx": class_idx,
                        "variant": name,
                        "rank": k + 1,
                        **{key: float(value[k]) for key, value in m.items()},
                    }
                )
            for k, value in prefix_error(g, p).items():
                prefix_rows.append(
                    {"class_idx": class_idx, "variant": name, "prefix": k, "rel_err_median": value}
                )
        print(f"[class {class_idx}] done", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(tables / "mean_choice_comparison.csv", index=False)
    prefix_frame = pd.DataFrame(prefix_rows)
    prefix_frame.to_csv(tables / "mean_choice_prefix.csv", index=False)

    pd.set_option("display.width", 240)
    agg = frame.groupby(["variant", "rank"])[
        ["bias_over_rms", "nrmse", "median_abs_over_rms", "sign_agreement", "rms_gen"]
    ].mean().reset_index()

    print("")
    print("=== rank-wise, class mean ===")
    for metric in ("bias_over_rms", "median_abs_over_rms", "nrmse", "sign_agreement"):
        pivot = agg[agg["rank"].isin(REPORT_RANKS)].pivot(
            index="rank", columns="variant", values=metric
        )
        print("")
        print(metric)
        print(pivot.to_string(float_format=lambda v: f"{v:.4f}"))

    print("")
    print("=== per-sample leading-k relative error, median over samples, class mean ===")
    pivot = prefix_frame.groupby(["variant", "prefix"])["rel_err_median"].mean().reset_index().pivot(
        index="prefix", columns="variant", values="rel_err_median"
    )
    print(pivot.to_string(float_format=lambda v: f"{v:.4f}"))

    print("")
    scale = agg[agg["variant"] == "A_mean_pt"].set_index("rank")["rms_gen"]
    shift = frame[frame["variant"] == "A_mean_pt"].groupby("rank")["bias_over_rms"].mean()
    print("mean-discrepancy contribution, |bias| / RMS under A:")
    print(shift[shift.index.isin(REPORT_RANKS)].to_string(float_format=lambda v: f"{v:+.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
