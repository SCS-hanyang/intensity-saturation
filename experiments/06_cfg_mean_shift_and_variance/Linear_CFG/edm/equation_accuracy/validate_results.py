#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import DENSE_WEIGHTS, RESULTS_ROOT, STATS_ROOT, atomic_json, discover_dense_classes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats-root", type=Path, default=STATS_ROOT)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    args = parser.parse_args()
    classes = discover_dense_classes(args.stats_root, DENSE_WEIGHTS)
    failures: list[str] = []
    basis_sizes, sample_counts = [], []
    for class_id in classes:
        path = args.results_root / "per_class" / f"class_{class_id}.npz"
        if not path.is_file():
            failures.append(f"missing class {class_id}")
            continue
        with np.load(path, allow_pickle=False) as data:
            basis_sizes.append(int(data["lambda_c"].size))
            sample_counts.extend(np.asarray(data["n_samples"]).reshape(-1).tolist())
            expected = (2, len(DENSE_WEIGHTS), data["lambda_c"].size)
            if data["empirical_mean"].shape != expected:
                failures.append(f"class {class_id}: mean shape {data['empirical_mean'].shape}")
            if data["empirical_variance"].shape != expected:
                failures.append(f"class {class_id}: variance shape {data['empirical_variance'].shape}")
            for key in ("lambda_c", "lambda_uc_projected", "log_h", "delta_pc",
                        "empirical_mean", "empirical_variance"):
                if not np.isfinite(data[key]).all():
                    failures.append(f"class {class_id}: non-finite {key}")
            if np.any(data["empirical_variance"] < 0):
                failures.append(f"class {class_id}: negative variance")

    top10 = pd.read_csv(args.results_root / "tables" / "top10_per_mode.csv")
    top10_rank = pd.read_csv(args.results_root / "tables" / "top10_rank_summary.csv")
    variance = pd.read_csv(args.results_root / "tables" / "variance_summary.csv")
    mean = pd.read_csv(args.results_root / "tables" / "mean_summary.csv")
    expected_top10 = len(classes) * 2 * (len(DENSE_WEIGHTS) - 1) * 10
    if len(top10) != expected_top10:
        failures.append(f"top10 rows {len(top10)} != {expected_top10}")
    if top10.duplicated(["class_id", "checkpoint", "stored_weight", "rank"]).any():
        failures.append("duplicate top10 rows")
    expected_rank_rows = 2 * (len(DENSE_WEIGHTS) - 1) * 10
    if len(top10_rank) != expected_rank_rows:
        failures.append(f"top10 rank rows {len(top10_rank)} != {expected_rank_rows}")
    if len(variance) != 70:
        failures.append(f"variance summary rows {len(variance)} != 70")
    if len(mean) != 28:
        failures.append(f"mean summary rows {len(mean)} != 28")

    report = {
        "status": "passed" if not failures else "failed",
        "n_classes": len(classes),
        "basis_size_min": min(basis_sizes) if basis_sizes else None,
        "basis_size_max": max(basis_sizes) if basis_sizes else None,
        "sample_count_min": min(sample_counts) if sample_counts else None,
        "sample_count_max": max(sample_counts) if sample_counts else None,
        "top10_rows": len(top10),
        "top10_rank_rows": len(top10_rank),
        "variance_summary_rows": len(variance),
        "mean_summary_rows": len(mean),
        "failures": failures,
    }
    atomic_json(args.results_root / "integrity.json", report)
    print(report)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
