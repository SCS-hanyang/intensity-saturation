#!/usr/bin/env python3
"""Measure paired ablation effects in fixed baseline-w1 RIS cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


THRESHOLDS = (.05, .10, .20, .50)


def summarize(before, after, threshold):
    selected = before >= threshold
    b, a = before[selected], after[selected]
    count = len(b)
    assert count > 0
    below = int(np.count_nonzero(a < threshold))
    decrease = int(np.count_nonzero(a < b))
    increase = int(np.count_nonzero(a > b))
    equal = int(np.count_nonzero(a == b))
    assert decrease + increase + equal == count
    assert below <= decrease
    return {
        "threshold": threshold,
        "cohort_count": count,
        "cohort_fraction_of_all": count / before.size,
        "below_threshold_count": below,
        "below_threshold_fraction_of_cohort": below / count,
        "remaining_above_threshold_count": count - below,
        "area_decreased_count": decrease,
        "area_decreased_fraction": decrease / count,
        "area_increased_count": increase,
        "area_increased_fraction": increase / count,
        "area_unchanged_count": equal,
        "baseline_mean_area": float(b.mean()),
        "ablated_mean_area": float(a.mean()),
        "mean_area_reduction": float((b - a).mean()),
        "relative_reduction_of_mean_area": float(1 - a.mean() / b.mean()),
        "mean_individual_relative_area_reduction": float(np.mean((b - a) / b)),
        "median_individual_area_reduction": float(np.median(b - a)),
        "contribution_to_all_sample_mean_reduction": float((b - a).sum() / before.size),
        "zero_area_after_count": int(np.count_nonzero(a == 0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/path/to/outputs/Covariance_ImageNetGenerated"))
    parser.add_argument("--reference-root", type=Path, default=Path('/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/summarize_baseline_ris_cohorts.py').parent / "results/original_projection_ris")
    parser.add_argument("--output-root", type=Path, default=Path('/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/summarize_baseline_ris_cohorts.py').parent / "results/baseline_ris_cohorts")
    args = parser.parse_args()
    reference = json.loads((args.reference_root / "analysis.json").read_text())
    class_ids = reference["class_ids"]
    original, ablated = [], []
    for cid in class_ids:
        root = args.data_root / f"class_{cid}/centered_eigenmode_ablation/w1"
        config = json.loads((root / "config.json").read_text())
        assert config["seeds"] == {"start": 0, "end": 9999}
        assert config["class_idx"] == cid and config["n_samples"] == 10000
        with np.load(root / "ris_metrics.npz") as data:
            assert int(data["class_idx"]) == cid
            assert float(data["alpha"]) == .95
            np.testing.assert_array_equal(data["ranks"], np.arange(1, 6))
            b = data["baseline_coverage"].astype(np.float64)
            a = data["ablated_coverage"].astype(np.float64)
        assert b.shape == (10000,) and a.shape == (10000, 5)
        assert np.isfinite(b).all() and np.isfinite(a).all()
        assert ((b >= 0) & (b <= 1)).all() and ((a >= 0) & (a <= 1)).all()
        np.testing.assert_array_equal(b * 4096, np.round(b * 4096))
        np.testing.assert_array_equal(a * 4096, np.round(a * 4096))
        original.append(b)
        ablated.append(a)
    before = np.stack(original)
    after = np.stack(ablated)
    assert before.shape == (57, 10000) and after.shape == (57, 10000, 5)
    rows = []
    for threshold in THRESHOLDS:
        for rank in range(5):
            row = summarize(before, after[:, :, rank], threshold)
            row.update(rank=rank + 1, n_classes=57, total_pairs=before.size)
            rows.append(row)
    table = pd.DataFrame(rows)
    # Check strict nesting and identical pre-intervention cohorts across modes.
    cohort_counts = [int(np.count_nonzero(before >= t)) for t in THRESHOLDS]
    assert all(x >= y for x, y in zip(cohort_counts, cohort_counts[1:]))
    assert (table.groupby("threshold")["cohort_count"].nunique() == 1).all()
    previous = pd.read_csv(args.reference_root / "tables/paired_rank_summary.csv")
    for rank in range(5):
        old = previous[previous["rank"] == rank + 1].iloc[0]
        np.testing.assert_allclose([before.mean(), after[:, :, rank].mean()],
                                   [old.baseline_mean_coverage, old.ablated_mean_coverage], atol=1e-8, rtol=1e-6)
        new = table[(table.threshold == .2) & (table["rank"] == rank + 1)].iloc[0]
        np.testing.assert_allclose(new.below_threshold_count / before.size, old.resolved_rate, atol=1e-14)
    per_class = []
    for ci, cid in enumerate(class_ids):
        for threshold in THRESHOLDS:
            if not np.any(before[ci] >= threshold):
                continue
            for rank in range(5):
                row = summarize(before[ci], after[ci, :, rank], threshold)
                row.update(class_idx=cid, rank=rank + 1)
                per_class.append(row)
    # Disjoint baseline severity bands exactly reconstruct the full-panel change.
    bands = (0., .05, .10, .20, .50, np.inf)
    decomposition = []
    for rank in range(5):
        for low, high in zip(bands, bands[1:]):
            selected = (before >= low) & (before < high)
            b, a = before[selected], after[:, :, rank][selected]
            delta = b - a
            decomposition.append({
                "rank": rank + 1, "baseline_area_low": low, "baseline_area_high": high,
                "count": len(b), "fraction_of_all": len(b) / before.size,
                "baseline_mean_area": b.mean(), "ablated_mean_area": a.mean(),
                "mean_area_reduction": delta.mean(),
                "contribution_to_all_sample_mean_reduction": delta.sum() / before.size,
                "gross_decrease_contribution": np.maximum(delta, 0).sum() / before.size,
                "gross_increase_contribution": np.maximum(-delta, 0).sum() / before.size,
            })
    band_table = pd.DataFrame(decomposition)
    for rank in range(5):
        subgroup = band_table[band_table["rank"] == rank + 1]
        assert subgroup["count"].sum() == before.size
        np.testing.assert_allclose(subgroup.contribution_to_all_sample_mean_reduction.sum(),
                                   np.mean(before - after[:, :, rank]), atol=1e-14)
    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "baseline_cohort_summary.csv", index=False)
    pd.DataFrame(per_class).to_csv(out / "baseline_cohort_per_class.csv", index=False)
    band_table.to_csv(out / "baseline_severity_decomposition.csv", index=False)
    definitions = {
        "class_ids": class_ids, "n_pairs": before.size, "thresholds": THRESHOLDS,
        "cohort": "fixed original w1 RIS area >= threshold; cohorts are nested and identical across removed modes",
        "ris_mask": "all RGB channels satisfy abs(value) > 0.95; area is qualifying pixels divided by 4096",
        "below_threshold_fraction": "number with ablated area < threshold divided by original cohort count",
        "area_decreased_fraction": "number with ablated area < original area divided by original cohort count",
        "mean_area_reduction": "mean(original area - ablated area) on all fixed-cohort images, including increases",
        "relative_reduction_of_mean_area": "1 - mean(ablated area)/mean(original area) on the fixed cohort",
        "mean_individual_relative_area_reduction": "mean((original area - ablated area)/original area) on the fixed cohort",
        "aggregation": "pooled sample-weighted; all 57 classes have 10000 original paired seeds",
        "validation": "seed and metric metadata, pixel-count quantization, nested cohorts, prior global statistics, prior 20% resolved counts, exact severity-band reconstruction",
        "data_root": str(args.data_root), "reference_root": str(args.reference_root),
    }
    (out / "analysis.json").write_text(json.dumps(definitions, indent=2) + "\n")
    display = table[["threshold", "rank", "cohort_count", "below_threshold_count", "below_threshold_fraction_of_cohort",
                     "area_decreased_fraction", "baseline_mean_area", "ablated_mean_area", "relative_reduction_of_mean_area"]]
    print(display.to_string(index=False), flush=True)
    print("\nU1 baseline-severity decomposition", flush=True)
    print(band_table[band_table["rank"] == 1].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
