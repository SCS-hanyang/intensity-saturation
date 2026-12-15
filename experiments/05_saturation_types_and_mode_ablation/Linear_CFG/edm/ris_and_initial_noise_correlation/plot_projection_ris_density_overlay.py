#!/usr/bin/env python3
"""Add coverage-weighted density above the original tau=20% main panels."""

import numpy as np
import pandas as pd

from aggregate import pooled_bin_estimates
from visualize import DEFAULT_RESULTS_ROOT, load_raw_arrays, plot_main


def main() -> None:
    root = DEFAULT_RESULTS_ROOT
    _, _, z, coverage, event = load_raw_arrays(root, alpha=0.95, tau=0.20)
    curves = pd.read_csv(root / "tables" / "signed_bins_two_way.csv")
    counts, _, means, rates = pooled_bin_estimates(z, coverage.astype(np.float64), event)
    # Confirm the saved point estimates and CIs belong to these data and threshold.
    for rank_index in range(z.shape[2]):
        rows = curves[curves["rank"] == rank_index + 1].sort_values("bin_index")
        np.testing.assert_array_equal(rows["n_samples"], counts[rank_index])
        np.testing.assert_allclose(rows["mean_coverage"], means[rank_index], atol=1e-12)
        np.testing.assert_allclose(rows["event_rate"], rates[rank_index], atol=1e-12)
    plot_main(root / "figures", z, event, curves, tau=0.20,
              output_name="main_projection_ris_tau20pct_with_coverage_density",
              coverage_density=coverage)


if __name__ == "__main__":
    main()
