#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_CHECKPOINTS = np.asarray(["sigma_low", "final"])
EXPECTED_WEIGHTS = np.asarray([2.0, 2.5, 3.0, 3.5, 5.0, 8.0, 10.0])
EXPECTED_CLASSES = 47
EXPECTED_BASIS_SIZE = 12288
EXPECTED_SAMPLES = 10000
EXPECTED_BLOCKS = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Validate PC-wise effect-size and Gaussian-KL result files.",
    )
    parser.add_argument("--input-root", type=Path, required=True)
    return parser.parse_args()


def require(condition: bool, message: str, checks: list[str]) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


def finite(array: np.ndarray) -> bool:
    return bool(np.isfinite(np.asarray(array)).all())


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def validate_file(path: Path, checks: list[str]) -> tuple[int, float, float]:
    with np.load(path, allow_pickle=False) as data:
        class_id = int(data["class_id"])
        checkpoints = data["checkpoints"].astype(str)
        weights = np.asarray(data["weights"], dtype=np.float64)
        shape = (EXPECTED_CHECKPOINTS.size, EXPECTED_WEIGHTS.size, EXPECTED_BASIS_SIZE)

        require(np.array_equal(checkpoints, EXPECTED_CHECKPOINTS), f"class {class_id}: checkpoints", checks)
        require(np.allclose(weights, EXPECTED_WEIGHTS), f"class {class_id}: weights", checks)
        require(np.allclose(data["formula_gamma"], weights - 1.0), f"class {class_id}: gamma=w-1", checks)
        require(data["log_h"].shape == (2, EXPECTED_BASIS_SIZE), f"class {class_id}: log_h shape", checks)
        require(data["baseline_mean"].shape == (2, EXPECTED_BASIS_SIZE), f"class {class_id}: baseline mean shape", checks)
        require(data["baseline_variance"].shape == (2, EXPECTED_BASIS_SIZE), f"class {class_id}: baseline variance shape", checks)
        require(data["n_samples"].shape == (2, 8), f"class {class_id}: sample-count shape", checks)
        require(bool(np.all(data["n_samples"] == EXPECTED_SAMPLES)), f"class {class_id}: 10000 samples per distribution", checks)
        require(bool(np.all(data["n_blocks"] == EXPECTED_BLOCKS)), f"class {class_id}: 100 paired blocks", checks)

        shaped_keys = (
            "predicted_log_variance_ratio",
            "predicted_std_change",
            "mean_shift_standardized",
            "log_variance_ratio",
            "log_variance_ratio_se",
            "log_variance_ratio_ci_low",
            "log_variance_ratio_ci_high",
            "variance_z",
            "kl_mean",
            "kl_variance",
            "kl_forward",
            "kl_symmetric",
            "kl_symmetric_bias_corrected",
            "kl_symmetric_ci_low",
            "kl_symmetric_ci_high",
            "wasserstein_normalized",
            "variance_direction_agreement",
            "variance_resolved",
            "mean_resolved",
        )
        for key in shaped_keys:
            require(data[key].shape == shape, f"class {class_id}: {key} shape", checks)

        finite_keys = tuple(key for key in shaped_keys if key not in {
            "variance_direction_agreement", "variance_resolved", "mean_resolved"
        })
        for key in finite_keys:
            require(finite(data[key]), f"class {class_id}: finite {key}", checks)

        nonnegative_keys = (
            "baseline_variance", "log_variance_ratio_se", "kl_mean", "kl_variance",
            "kl_forward", "kl_symmetric", "kl_symmetric_bias_corrected",
            "wasserstein_normalized",
        )
        minimum = min(float(np.min(data[key])) for key in nonnegative_keys)
        require(minimum >= -1e-7, f"class {class_id}: nonnegative variance/divergence metrics", checks)

        predicted_log = (weights[None, :, None] - 1.0) * data["log_h"][:, None, :]
        require(np.allclose(data["predicted_log_variance_ratio"], predicted_log, rtol=2e-5, atol=2e-6), f"class {class_id}: predicted log-variance formula", checks)
        require(np.allclose(data["predicted_std_change"], np.expm1(0.5 * predicted_log), rtol=2e-5, atol=2e-6), f"class {class_id}: predicted standard-deviation formula", checks)
        require(np.allclose(data["kl_forward"], data["kl_mean"] + data["kl_variance"], rtol=2e-4, atol=2e-7), f"class {class_id}: forward KL decomposition", checks)
        require(bool(np.all(data["log_variance_ratio_ci_low"] <= data["log_variance_ratio_ci_high"])), f"class {class_id}: variance CI order", checks)
        require(bool(np.all(data["kl_symmetric_ci_low"] <= data["kl_symmetric_ci_high"])), f"class {class_id}: symmetric-KL CI order", checks)

        expected_agreement = (
            np.signbit(data["predicted_log_variance_ratio"])
            == np.signbit(data["log_variance_ratio"])
        )
        require(np.array_equal(data["variance_direction_agreement"].astype(bool), expected_agreement), f"class {class_id}: direction agreement", checks)
        return class_id, minimum, float(np.max(data["kl_symmetric_bias_corrected"]))


def main() -> None:
    args = parse_args()
    files = sorted(
        (args.input_root / "per_class").glob("class_*.npz"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    checks: list[str] = []
    require(len(files) == EXPECTED_CLASSES, "47 per-class files", checks)
    class_ids: list[int] = []
    minima: list[float] = []
    maxima: list[float] = []
    for path in files:
        class_id, minimum, maximum = validate_file(path, checks)
        class_ids.append(class_id)
        minima.append(minimum)
        maxima.append(maximum)
    require(len(set(class_ids)) == EXPECTED_CLASSES, "47 unique classes", checks)

    summary = json.loads((args.input_root / "summary.json").read_text())
    require(summary["n_classes"] == EXPECTED_CLASSES, "summary class count", checks)
    require(summary["basis_size"] == EXPECTED_BASIS_SIZE, "summary basis size", checks)
    require(summary["top10_rows"] == EXPECTED_CLASSES * 2 * 7 * 10, "top-10 row count", checks)
    require(summary["all_pc_rank_rows"] == 2 * 7 * EXPECTED_BASIS_SIZE, "all-PC rank row count", checks)

    top10 = pd.read_csv(args.input_root / "tables" / "top10_effect_size.csv")
    all_pc = pd.read_csv(args.input_root / "tables" / "all_pc_rank_summary.csv.gz")
    require(len(top10) == EXPECTED_CLASSES * 2 * 7 * 10, "top-10 table row count", checks)
    require(len(all_pc) == 2 * 7 * EXPECTED_BASIS_SIZE, "all-PC table row count", checks)

    figures = sorted((args.input_root / "figures").glob("*.png"))
    require(len(figures) == 8, "eight effect-size figures", checks)
    require(all(path.stat().st_size > 0 for path in figures), "nonempty figures", checks)

    payload: dict[str, object] = {
        "status": "passed",
        "checks_passed": len(checks),
        "n_classes": len(class_ids),
        "class_ids": class_ids,
        "basis_size": EXPECTED_BASIS_SIZE,
        "guided_weights": EXPECTED_WEIGHTS.tolist(),
        "checkpoints": EXPECTED_CHECKPOINTS.tolist(),
        "samples_per_distribution": EXPECTED_SAMPLES,
        "paired_seed_blocks": EXPECTED_BLOCKS,
        "top10_rows": len(top10),
        "all_pc_rank_rows": len(all_pc),
        "figures": [path.name for path in figures],
        "minimum_nonnegative_metric": min(minima),
        "maximum_bias_corrected_symmetric_kl": max(maxima),
    }
    atomic_json(args.input_root / "integrity.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
