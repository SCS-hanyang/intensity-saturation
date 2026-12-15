#!/usr/bin/env python3
"""Validate raw arrays and aggregate artifacts for the RIS correlation experiment."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/validate.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
N_PIXELS = 64 * 64


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def add_check(
    checks: list[dict[str, Any]],
    name: str,
    passed: bool,
    detail: str,
) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})


def validate_raw(path: Path, checks: list[dict[str, Any]]) -> dict[str, Any]:
    with np.load(path) as data:
        required = {
            "class_idx",
            "seed_values",
            "sigma_t",
            "top_ranks",
            "lower_ranks",
            "alphas",
            "z_top",
            "z_lower",
            "z_random",
            "raw_projection_top",
            "linear_coeff_pred_top",
            "absolute_count",
            "same_sign_count",
            "black_count",
            "white_count",
        }
        missing = sorted(required - set(data.files))
        add_check(checks, f"{path.name}:required_keys", len(missing) == 0, f"missing={missing}")
        if missing:
            return {"path": str(path), "valid": False}

        class_idx = int(data["class_idx"])
        seeds = data["seed_values"]
        z_groups = {
            "top": data["z_top"].astype(np.float64),
            "lower": data["z_lower"].astype(np.float64),
            "random": data["z_random"].astype(np.float64),
        }
        alphas = data["alphas"].astype(np.float64)
        counts = data["absolute_count"].astype(np.int64)
        same = data["same_sign_count"].astype(np.int64)
        black = data["black_count"].astype(np.int64)
        white = data["white_count"].astype(np.int64)
        n_samples = int(seeds.size)

        expected_shape = (alphas.size, n_samples)
        add_check(
            checks,
            f"class_{class_idx}:count_shape",
            counts.shape == expected_shape,
            f"shape={counts.shape}, expected={expected_shape}",
        )
        add_check(
            checks,
            f"class_{class_idx}:count_range",
            bool(np.all((counts >= 0) & (counts <= N_PIXELS))),
            f"min={counts.min()}, max={counts.max()}",
        )
        add_check(
            checks,
            f"class_{class_idx}:same_sign_subset",
            bool(np.all(same <= counts)),
            f"max_excess={int(np.max(same.astype(np.int64) - counts.astype(np.int64)))}",
        )
        add_check(
            checks,
            f"class_{class_idx}:black_white_partition",
            bool(np.array_equal(same, black + white)),
            "same_sign_count equals black_count + white_count",
        )
        alpha_order = np.argsort(alphas)
        sorted_counts = counts[alpha_order]
        nested = bool(np.all(sorted_counts[:-1] >= sorted_counts[1:]))
        add_check(
            checks,
            f"class_{class_idx}:alpha_nesting",
            nested,
            f"alphas={alphas[alpha_order].tolist()}",
        )

        sigma_t = float(data["sigma_t"])
        raw_projection = data["raw_projection_top"].astype(np.float64)
        projection_error = float(np.max(np.abs(raw_projection - sigma_t * z_groups["top"])))
        add_check(
            checks,
            f"class_{class_idx}:raw_projection",
            projection_error < 2e-4,
            f"max_abs_error={projection_error:.3e}",
        )
        add_check(
            checks,
            f"class_{class_idx}:linear_prediction_finite",
            bool(np.isfinite(data["linear_coeff_pred_top"]).all()),
            f"shape={data['linear_coeff_pred_top'].shape}",
        )

        moment_tolerance = max(0.08, 4.0 / math.sqrt(max(n_samples, 1)))
        std_tolerance = max(0.08, 4.0 / math.sqrt(max(2 * n_samples, 1)))
        for name, values in z_groups.items():
            finite = bool(np.isfinite(values).all())
            mean = values.mean(axis=0)
            std = values.std(axis=0)
            correlation = np.corrcoef(values, rowvar=False)
            off_diagonal = correlation - np.eye(correlation.shape[0])
            max_off_diagonal = float(np.max(np.abs(off_diagonal)))
            correlation_tolerance = max(0.12, 5.0 / math.sqrt(max(n_samples, 1)))
            passed = bool(
                finite
                and np.max(np.abs(mean)) < moment_tolerance
                and np.max(np.abs(std - 1.0)) < std_tolerance
                and max_off_diagonal < correlation_tolerance
            )
            add_check(
                checks,
                f"class_{class_idx}:{name}_gaussian_moments",
                passed,
                f"max_abs_mean={np.max(np.abs(mean)):.3f}, "
                f"max_abs_std_error={np.max(np.abs(std - 1.0)):.3f}, "
                f"max_abs_corr={max_off_diagonal:.3f}",
            )

        primary_index = int(np.argmin(np.abs(alphas - 0.95)))
        coverage = counts[primary_index].astype(np.float64) / N_PIXELS
        return {
            "path": str(path),
            "class_idx": class_idx,
            "n_samples": n_samples,
            "mean_coverage": float(coverage.mean()),
            "severe_event_rate": float(np.mean(coverage >= 0.20)),
            "valid": True,
        }


def validate_tables(results_root: Path, checks: list[dict[str, Any]]) -> None:
    tables = results_root / "tables"
    requirements = {
        "per_class_direction_metrics.csv": {"class_idx", "direction_set", "rank"},
        "direction_summary.csv": {"direction_set", "rank", "spearman_abs_coverage_mean"},
        "signed_bins_two_way.csv": {"rank", "mean_coverage", "event_rate"},
        "top5_tail_summary.csv": {"rank", "threshold", "risk_ratio", "tail_recall"},
        "combined_tail_summary.csv": {"score", "threshold", "risk_ratio"},
        "seed_permutation_summary.csv": {"rank", "observed_spearman_mean"},
        "definition_sensitivity.csv": {
            "mask_definition",
            "alpha",
            "tau",
            "rank",
            "risk_ratio_t2_mean",
        },
    }
    for filename, columns in requirements.items():
        path = tables / filename
        if not path.is_file():
            add_check(checks, f"table:{filename}", False, "file is missing")
            continue
        frame = pd.read_csv(path)
        missing = sorted(columns - set(frame.columns))
        passed = len(frame) > 0 and len(missing) == 0
        add_check(
            checks,
            f"table:{filename}",
            passed,
            f"rows={len(frame)}, missing_columns={missing}",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--expected-classes", type=int, default=57)
    parser.add_argument("--require-tables", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_root = args.results_root.resolve()
    raw_paths = sorted((results_root / "raw").glob("class_*.npz"))
    checks: list[dict[str, Any]] = []
    add_check(
        checks,
        "raw_class_count",
        len(raw_paths) == args.expected_classes,
        f"found={len(raw_paths)}, expected={args.expected_classes}",
    )
    class_reports = [validate_raw(path, checks) for path in raw_paths]
    if args.require_tables:
        validate_tables(results_root, checks)
    passed = all(check["passed"] for check in checks)
    report = {
        "passed": passed,
        "expected_classes": args.expected_classes,
        "raw_class_count": len(raw_paths),
        "checks": checks,
        "classes": class_reports,
    }
    atomic_json(results_root / "validation.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
