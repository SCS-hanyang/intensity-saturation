#!/usr/bin/env python3
"""Audit the leading ten modes of a wide cache against the original cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_logsnr_collapse import discover_and_load


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/validate_wide_mode_cache.py').parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument(
        "--wide-root",
        type=Path,
        default=SCRIPT_DIR / "results" / "wide_mode_trajectories_top50",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = discover_and_load(args.reference_root.resolve())
    wide = discover_and_load(args.wide_root.resolve())
    if not np.array_equal(reference.class_ids, wide.class_ids):
        raise AssertionError("class IDs differ")
    if not np.array_equal(reference.seeds, wide.seeds):
        raise AssertionError("seeds differ")
    if not np.array_equal(reference.sigmas, wide.sigmas):
        raise AssertionError("sigma schedules differ")
    eigenvalue_delta = np.abs(
        reference.eigenvalues - wide.eigenvalues[:, : reference.eigenvalues.shape[1]]
    )
    r2_delta = np.abs(reference.r2 - wide.r2[:, :, : reference.r2.shape[2]])

    state_max = 0.0
    state_rmse_numerator = 0.0
    state_count = 0
    for class_idx in reference.class_ids:
        tag = f"class_{int(class_idx):03d}"
        with np.load(
            args.reference_root / "_shared" / "per_class" / tag / "trajectory_coefficients.npz",
            allow_pickle=False,
        ) as payload:
            original_state = np.asarray(payload["state_coeff"], dtype=np.float64)
        with np.load(
            args.wide_root / "_shared" / "per_class" / tag / "trajectory_coefficients.npz",
            allow_pickle=False,
        ) as payload:
            wide_state = np.asarray(payload["state_coeff"][:, :, :10], dtype=np.float64)
        difference = wide_state - original_state
        state_max = max(state_max, float(np.max(np.abs(difference))))
        state_rmse_numerator += float(np.sum(difference**2))
        state_count += difference.size

    summary = {
        "classes": int(reference.class_ids.size),
        "seeds": int(reference.seeds.size),
        "states": int(reference.sigmas.size),
        "compared_modes": int(reference.eigenvalues.shape[1]),
        "eigenvalue_max_abs_difference": float(np.max(eigenvalue_delta)),
        "state_coefficient_max_abs_difference": state_max,
        "state_coefficient_rmse": float(np.sqrt(state_rmse_numerator / state_count)),
        "r2_max_abs_difference": float(np.max(r2_delta)),
        "r2_rmse": float(np.sqrt(np.mean(r2_delta**2))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
