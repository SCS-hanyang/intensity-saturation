#!/usr/bin/env python3
"""Compare top-10, top-30, and top-50 mode-held-out H validation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/compare_wide_mode_validation.py').parent
DEFAULT_ROOT = SCRIPT_DIR / "results" / "wide_mode_validation"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def subset_metrics(rows: list[dict[str, str]], lower: int, upper: int) -> dict[str, float]:
    selected = [row for row in rows if lower <= int(row["rank"]) <= upper]
    observed = np.asarray([float(row["observed_h_final"]) for row in selected])
    predicted = np.asarray([float(row["factor_h_final"]) for row in selected])
    class_ids = sorted({int(row["class_position"]) for row in selected})
    within = []
    for class_position in class_ids:
        group = [row for row in selected if int(row["class_position"]) == class_position]
        if len(group) >= 3:
            x = np.asarray([float(row["observed_h_final"]) for row in group])
            y = np.asarray([float(row["factor_h_final"]) for row in group])
            within.append(float(np.corrcoef(x, y)[0, 1]))
    return {
        "ranks_lower": lower,
        "ranks_upper": upper,
        "rows": len(selected),
        "trajectory_nrmse_median": float(np.median([
            float(row["factor_trajectory_nrmse"]) for row in selected
        ])),
        "endpoint_relative_error_median": float(np.median([
            float(row["factor_endpoint_relative_error"]) for row in selected
        ])),
        "global_endpoint_correlation": float(np.corrcoef(observed, predicted)[0, 1]),
        "within_class_endpoint_correlation_median": float(np.nanmedian(within))
        if within
        else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    output_rows: list[dict[str, Any]] = []
    comparison: dict[str, Any] = {"mode_counts": {}}

    for count in (10, 30, 50):
        result_root = root / f"top{count}"
        summary = json.loads((result_root / "summary.json").read_text())
        rows = read_csv(result_root / "tables" / "mode_heldout_predictions.csv")
        factor = summary["absolute_factorization"]["models"]["factor"]
        all_modes = subset_metrics(rows, 1, count)
        leading_ten = subset_metrics(rows, 1, 10)
        bands = {"1-10": leading_ten}
        if count >= 30:
            bands["11-30"] = subset_metrics(rows, 11, 30)
        if count >= 50:
            bands["31-50"] = subset_metrics(rows, 31, 50)
        comparison["mode_counts"][str(count)] = {
            "all_modes": all_modes,
            "leading_ten": leading_ten,
            "rank_bands": bands,
            "factorization_summary": factor,
            "mediation": summary["absolute_factorization"]["mediation"],
            "forcing_ordering": summary["forcing_ordering"],
        }
        output_rows.append({
            "fit_modes": count,
            "evaluation_ranks": f"1-{count}",
            **{key: all_modes[key] for key in (
                "trajectory_nrmse_median",
                "endpoint_relative_error_median",
                "global_endpoint_correlation",
                "within_class_endpoint_correlation_median",
            )},
        })
        output_rows.append({
            "fit_modes": count,
            "evaluation_ranks": "1-10",
            **{key: leading_ten[key] for key in (
                "trajectory_nrmse_median",
                "endpoint_relative_error_median",
                "global_endpoint_correlation",
                "within_class_endpoint_correlation_median",
            )},
        })

    (root / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    with (root / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    counts = np.asarray([10, 30, 50])
    all_values = [comparison["mode_counts"][str(count)]["all_modes"] for count in counts]
    leading_values = [
        comparison["mode_counts"][str(count)]["leading_ten"] for count in counts
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), constrained_layout=True)
    specs = (
        ("trajectory_nrmse_median", "trajectory NRMSE", "lower is better"),
        ("endpoint_relative_error_median", "endpoint relative error", "lower is better"),
        ("within_class_endpoint_correlation_median", "within-class endpoint correlation", "higher is better"),
    )
    for axis, (key, label, subtitle) in zip(axes, specs):
        axis.plot(counts, [item[key] for item in all_values], "o-", label="all fitted ranks")
        axis.plot(counts, [item[key] for item in leading_values], "s--", label="ranks 1–10 only")
        axis.set_xticks(counts)
        axis.set_xlabel("number of modes in leave-one-mode-out fit")
        axis.set_ylabel(label)
        axis.set_title(subtitle)
        axis.grid(alpha=0.25)
    axes[0].legend()
    figure_root = root / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_root / "mode_count_comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
