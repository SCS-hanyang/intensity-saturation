#!/usr/bin/env python3
"""Show conservation of mean RIS coverage under projection-rank reordering."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from visualize import DEFAULT_RESULTS_ROOT, load_raw_arrays, finish


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--bins", type=int, default=100)
    args = parser.parse_args()
    _, _, z, coverage, _ = load_raw_arrays(args.results_root, alpha=0.95, tau=0.05)
    # Use float64 so accumulation does not lose precision in the conservation check.
    values = coverage.reshape(-1).astype(np.float64)
    n = values.size
    if not 1 <= args.bins <= n:
        parser.error("--bins must be between 1 and the number of samples")
    if not np.isfinite(values).all() or not np.isfinite(z).all():
        raise ValueError("nonfinite coverage or projection values")
    boundaries = np.linspace(0, n, args.bins + 1, dtype=np.int64)
    edges = boundaries / n
    counts = np.diff(boundaries)
    overall_mean = values.mean()
    figure, axes = plt.subplots(1, 5, figsize=(16.5, 3.8), sharex=True, sharey=True)
    rows = []
    for rank, axis in enumerate(axes):
        projection = z[:, :, rank].reshape(-1)
        # Rank bins retain every sample; tied values are ordered stably.
        order = np.argsort(projection, kind="stable")
        ordered = values[order]
        means = np.add.reduceat(ordered, boundaries[:-1]) / counts
        area = float(np.sum(means * np.diff(edges)))
        np.testing.assert_allclose(area, overall_mean, rtol=0, atol=1e-14)
        axis.stairs(means, edges, baseline=0, fill=True, color="#1f77b4", alpha=0.22)
        axis.stairs(means, edges, color="#1f77b4", linewidth=1.5)
        axis.axhline(overall_mean, color="0.25", linestyle="--", linewidth=1.1)
        axis.set_title(rf"$u_{{{rank + 1}}}$")
        axis.text(0.5, 0.94, f"Area = {area:.8f}", transform=axis.transAxes,
                  ha="center", va="top", fontsize=10)
        axis.set_xlabel("Projection rank quantile")
        axis.set_xlim(0, 1)
        axis.set_ylim(bottom=0)
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.grid(axis="y", alpha=0.15)
        for b, mean in enumerate(means):
            rows.append(dict(rank=rank + 1, bin_index=b, quantile_left=edges[b],
                             quantile_right=edges[b + 1], n_samples=int(counts[b]),
                             mean_coverage=mean, area_contribution=mean * (edges[b + 1] - edges[b])))
        print(f"u{rank + 1}: N={n}, area={area:.12f}, global_mean={overall_mean:.12f}")
    axes[0].set_ylabel("Mean RIS coverage")
    figure.suptitle("Same samples, reordered by initial-noise projection", fontsize=14)
    figure.text(0.5, -0.025,
                f"{n:,} samples per panel; {args.bins} rank bins; shaded area = overall mean coverage "
                f"({overall_mean:.6%}, dashed line). Coverage uses intensity threshold α = 0.95.",
                ha="center", fontsize=10)
    stem = "main_projection_ris_quantile_coverage"
    tables = args.results_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tables / f"{stem}.csv", index=False)
    finish(figure, args.results_root / "figures" / stem)


if __name__ == "__main__":
    main()
