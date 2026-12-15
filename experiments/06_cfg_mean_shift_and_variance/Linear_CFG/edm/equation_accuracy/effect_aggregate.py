#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from common import CHECKPOINT_SIGMAS, RESULTS_ROOT, atomic_json, sha256_files


HERE = Path('/path/to/workspace/Linear_CFG/edm/equation_accuracy/effect_aggregate.py').parent
DEFAULT_INPUT_ROOT = RESULTS_ROOT / "effect_size_analysis"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Aggregate PC-wise distribution effects and finite-sample diagnostics.",
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260825)
    return parser.parse_args()


def load_records(input_root: Path) -> tuple[list[int], list[dict[str, np.ndarray]]]:
    paths = sorted(
        (input_root / "per_class").glob("class_*.npz"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    if not paths:
        raise FileNotFoundError(f"no per-class effect files found in {input_root}")
    classes: list[int] = []
    records: list[dict[str, np.ndarray]] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            record = {key: data[key] for key in data.files}
        class_id = int(record["class_id"])
        classes.append(class_id)
        records.append(record)
    return classes, records


def direction_metrics(predicted_log: np.ndarray, empirical_log: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(predicted_log) & np.isfinite(empirical_log)
    predicted = np.asarray(predicted_log)[valid] > 0.0
    empirical = np.asarray(empirical_log)[valid] > 0.0
    if predicted.size == 0:
        return {
            "n_modes": 0.0,
            "direction_accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "mcc": float("nan"),
            "h_gt1_agreement": float("nan"),
            "h_lt1_agreement": float("nan"),
        }
    tp = float(np.sum(predicted & empirical))
    tn = float(np.sum(~predicted & ~empirical))
    fp = float(np.sum(predicted & ~empirical))
    fn = float(np.sum(~predicted & empirical))
    recall_increase = tp / (tp + fn) if tp + fn else float("nan")
    recall_decrease = tn / (tn + fp) if tn + fp else float("nan")
    balanced = float(np.nanmean([recall_increase, recall_decrease]))
    denominator = math.sqrt(
        max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 0.0)
    )
    return {
        "n_modes": float(predicted.size),
        "direction_accuracy": (tp + tn) / predicted.size,
        "balanced_accuracy": balanced,
        "mcc": (tp * tn - fp * fn) / denominator if denominator > 0 else float("nan"),
        "h_gt1_agreement": tp / (tp + fp) if tp + fp else float("nan"),
        "h_lt1_agreement": tn / (tn + fn) if tn + fn else float("nan"),
    }


def class_group_metrics(
    record: dict[str, np.ndarray],
    checkpoint_index: int,
    weight_index: int,
    mask: np.ndarray,
) -> dict[str, float]:
    mask = np.asarray(mask, dtype=bool)
    predicted_log = np.asarray(
        record["predicted_log_variance_ratio"][checkpoint_index, weight_index],
        dtype=np.float64,
    )
    empirical_log = np.asarray(
        record["log_variance_ratio"][checkpoint_index, weight_index],
        dtype=np.float64,
    )
    resolved = np.asarray(
        record["variance_resolved"][checkpoint_index, weight_index], dtype=bool
    )
    finite = mask & np.isfinite(predicted_log) & np.isfinite(empirical_log)
    selected_count = int(finite.sum())
    if selected_count == 0:
        return {"n_modes": 0.0}
    metrics = direction_metrics(predicted_log[finite], empirical_log[finite])
    resolved_selected = finite & resolved
    resolved_metrics = direction_metrics(
        predicted_log[resolved_selected], empirical_log[resolved_selected]
    )

    def median(name: str, absolute: bool = False) -> float:
        values = np.asarray(record[name][checkpoint_index, weight_index], dtype=np.float64)[finite]
        if absolute:
            values = np.abs(values)
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else float("nan")

    metrics.update({
        "resolved_fraction": float(resolved_selected.sum() / selected_count),
        "resolved_direction_accuracy": resolved_metrics.get(
            "direction_accuracy", float("nan")
        ),
        "mean_resolved_fraction": float(
            np.asarray(record["mean_resolved"][checkpoint_index, weight_index], dtype=bool)[finite].mean()
        ),
        "snr_ge_2_fraction": float(
            (np.abs(np.asarray(record["variance_z"][checkpoint_index, weight_index])[finite]) >= 2.0).mean()
        ),
        "median_abs_predicted_std_change": median("predicted_std_change", True),
        "median_abs_empirical_std_change": median("empirical_std_change", True),
        "median_abs_mean_shift_standardized": median(
            "mean_shift_standardized", True
        ),
        "median_abs_variance_z": median("variance_z", True),
        "median_log_variance_se": median("log_variance_ratio_se"),
        "median_kl_forward": median("kl_forward"),
        "median_kl_symmetric": median("kl_symmetric"),
        "median_kl_symmetric_bias_corrected": median(
            "kl_symmetric_bias_corrected"
        ),
        "median_kl_mean": median("kl_mean"),
        "median_kl_variance": median("kl_variance"),
        "median_wasserstein_normalized": median("wasserstein_normalized"),
        "median_abs_variance_log_residual": median("variance_log_residual", True),
    })
    return metrics


def macro_and_ci(
    class_rows: list[dict[str, float]],
    reps: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    keys = sorted({key for row in class_rows for key in row if key != "class_id"})
    matrix = np.asarray(
        [[float(row.get(key, np.nan)) for key in keys] for row in class_rows],
        dtype=np.float64,
    )
    result: dict[str, float] = {}
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        point = np.nanmean(matrix, axis=0)
    if reps > 0:
        indices = rng.integers(0, matrix.shape[0], size=(reps, matrix.shape[0]))
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.simplefilter("ignore", category=RuntimeWarning)
            draws = np.nanmean(matrix[indices], axis=1)
            low, high = np.nanquantile(draws, [0.025, 0.975], axis=0)
    else:
        low = high = np.full(len(keys), np.nan)
    for key, value, lower, upper in zip(keys, point, low, high):
        result[f"{key}_macro"] = float(value)
        result[f"{key}_macro_ci_low"] = float(lower)
        result[f"{key}_macro_ci_high"] = float(upper)
    return result


def write_csv(path: Path, frame: pd.DataFrame, compressed: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    compression = "gzip" if compressed else None
    frame.to_csv(temp, index=False, compression=compression)
    os.replace(temp, path)


def rank_bin_masks(size: int) -> list[tuple[str, np.ndarray]]:
    ranks = np.arange(1, size + 1)
    definitions = (
        ("1-10", 1, 10),
        ("11-100", 11, 100),
        ("101-1000", 101, 1000),
        ("1001-4096", 1001, 4096),
        ("4097-12288", 4097, size),
    )
    return [
        (label, (ranks >= lower) & (ranks <= min(upper, size)))
        for label, lower, upper in definitions
        if lower <= size
    ]


def effect_bin_masks(values: np.ndarray) -> list[tuple[str, np.ndarray]]:
    absolute = np.abs(values)
    return [
        ("<0.5%", absolute < 0.005),
        ("0.5-1%", (absolute >= 0.005) & (absolute < 0.01)),
        ("1-2%", (absolute >= 0.01) & (absolute < 0.02)),
        ("2-5%", (absolute >= 0.02) & (absolute < 0.05)),
        (">=5%", absolute >= 0.05),
    ]


def snr_bin_masks(values: np.ndarray) -> list[tuple[str, np.ndarray]]:
    absolute = np.abs(values)
    return [
        ("|z|<1", absolute < 1.0),
        ("1<=|z|<2", (absolute >= 1.0) & (absolute < 2.0)),
        ("|z|>=2", absolute >= 2.0),
    ]


def aggregate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    rng = np.random.default_rng(args.seed)
    classes, records = load_records(args.input_root)
    weights = np.asarray(records[0]["weights"], dtype=np.float64)
    checkpoints = [str(x) for x in records[0]["checkpoints"]]
    basis_size = int(records[0]["lambda_c"].size)
    for class_id, record in zip(classes, records):
        if record["lambda_c"].size != basis_size:
            raise ValueError(f"basis-size mismatch for class {class_id}")
        if not np.array_equal(record["weights"], weights):
            raise ValueError(f"weight mismatch for class {class_id}")

    top10_rows: list[dict[str, Any]] = []
    for class_id, record in zip(classes, records):
        for checkpoint_index, checkpoint in enumerate(checkpoints):
            for weight_index, weight in enumerate(weights):
                for rank in range(min(10, basis_size)):
                    row: dict[str, Any] = {
                        "class_id": class_id,
                        "checkpoint": checkpoint,
                        "sigma": CHECKPOINT_SIGMAS[checkpoint],
                        "stored_weight": float(weight),
                        "formula_gamma": float(weight - 1.0),
                        "rank": rank + 1,
                        "lambda_c": float(record["lambda_c"][rank]),
                        "baseline_std": float(
                            np.sqrt(record["baseline_variance"][checkpoint_index, rank])
                        ),
                    }
                    for name in (
                        "predicted_std_change",
                        "predicted_log_variance_ratio",
                        "mean_shift_raw",
                        "mean_shift_standardized",
                        "mean_shift_standardized_se",
                        "mean_shift_standardized_ci_low",
                        "mean_shift_standardized_ci_high",
                        "mean_shift_z",
                        "log_variance_ratio",
                        "log_variance_ratio_se",
                        "log_variance_ratio_ci_low",
                        "log_variance_ratio_ci_high",
                        "empirical_std_change",
                        "empirical_std_change_ci_low",
                        "empirical_std_change_ci_high",
                        "variance_z",
                        "kl_mean",
                        "kl_variance",
                        "kl_forward",
                        "kl_symmetric",
                        "kl_symmetric_bias_corrected",
                        "kl_symmetric_se",
                        "kl_symmetric_ci_low",
                        "kl_symmetric_ci_high",
                        "wasserstein_normalized",
                        "variance_log_residual",
                    ):
                        row[name] = float(record[name][checkpoint_index, weight_index, rank])
                    row["variance_resolved"] = int(
                        record["variance_resolved"][checkpoint_index, weight_index, rank]
                    )
                    row["mean_resolved"] = int(
                        record["mean_resolved"][checkpoint_index, weight_index, rank]
                    )
                    row["variance_direction_agreement"] = int(
                        record["variance_direction_agreement"][checkpoint_index, weight_index, rank]
                    )
                    top10_rows.append(row)

    rank_frames: list[pd.DataFrame] = []
    bin_rows: dict[str, list[dict[str, Any]]] = {
        "rank": [],
        "effect": [],
        "snr": [],
        "agreement": [],
    }

    for checkpoint_index, checkpoint in enumerate(checkpoints):
        for weight_index, weight in enumerate(weights):
            def stack(name: str) -> np.ndarray:
                return np.stack(
                    [
                        np.asarray(record[name][checkpoint_index, weight_index], dtype=np.float64)
                        for record in records
                    ]
                )

            predicted_log = stack("predicted_log_variance_ratio")
            predicted_std = stack("predicted_std_change")
            empirical_log = stack("log_variance_ratio")
            empirical_std = stack("empirical_std_change")
            mean_shift = stack("mean_shift_standardized")
            variance_z = stack("variance_z")
            variance_se = stack("log_variance_ratio_se")
            resolved = stack("variance_resolved").astype(bool)
            mean_resolved = stack("mean_resolved").astype(bool)
            agreement = (np.signbit(predicted_log) == np.signbit(empirical_log))
            kl_forward = stack("kl_forward")
            kl_symmetric = stack("kl_symmetric")
            kl_symmetric_bc = stack("kl_symmetric_bias_corrected")
            kl_mean = stack("kl_mean")
            kl_variance = stack("kl_variance")
            wasserstein = stack("wasserstein_normalized")
            residual = stack("variance_log_residual")
            baseline_std = np.sqrt(
                np.stack(
                    [
                        np.asarray(record["baseline_variance"][checkpoint_index], dtype=np.float64)
                        for record in records
                    ]
                )
            )
            lambda_c = np.stack(
                [np.asarray(record["lambda_c"], dtype=np.float64) for record in records]
            )

            resolved_count = resolved.sum(axis=0)
            resolved_correct = (resolved & agreement).sum(axis=0)
            predicted_increase = predicted_log > 0.0
            predicted_decrease = predicted_log < 0.0
            empirical_increase = empirical_log > 0.0
            h_gt1_count = predicted_increase.sum(axis=0)
            h_lt1_count = predicted_decrease.sum(axis=0)
            rank_frames.append(pd.DataFrame({
                "checkpoint": checkpoint,
                "sigma": CHECKPOINT_SIGMAS[checkpoint],
                "stored_weight": float(weight),
                "formula_gamma": float(weight - 1.0),
                "rank": np.arange(1, basis_size + 1),
                "n_classes": len(classes),
                "median_lambda_c": np.nanmedian(lambda_c, axis=0),
                "median_baseline_std": np.nanmedian(baseline_std, axis=0),
                "median_abs_predicted_std_change": np.nanmedian(np.abs(predicted_std), axis=0),
                "median_abs_empirical_std_change": np.nanmedian(np.abs(empirical_std), axis=0),
                "median_empirical_std_change": np.nanmedian(empirical_std, axis=0),
                "median_abs_mean_shift_standardized": np.nanmedian(np.abs(mean_shift), axis=0),
                "median_mean_shift_standardized": np.nanmedian(mean_shift, axis=0),
                "median_log_variance_se": np.nanmedian(variance_se, axis=0),
                "median_abs_variance_z": np.nanmedian(np.abs(variance_z), axis=0),
                "median_kl_forward": np.nanmedian(kl_forward, axis=0),
                "median_kl_symmetric": np.nanmedian(kl_symmetric, axis=0),
                "median_kl_symmetric_bias_corrected": np.nanmedian(kl_symmetric_bc, axis=0),
                "median_kl_mean": np.nanmedian(kl_mean, axis=0),
                "median_kl_variance": np.nanmedian(kl_variance, axis=0),
                "median_wasserstein_normalized": np.nanmedian(wasserstein, axis=0),
                "median_abs_variance_log_residual": np.nanmedian(np.abs(residual), axis=0),
                "direction_accuracy": agreement.mean(axis=0),
                "resolved_fraction": resolved.mean(axis=0),
                "mean_resolved_fraction": mean_resolved.mean(axis=0),
                "resolved_direction_accuracy": np.divide(
                    resolved_correct,
                    resolved_count,
                    out=np.full(basis_size, np.nan),
                    where=resolved_count > 0,
                ),
                "h_gt1_agreement": np.divide(
                    (predicted_increase & empirical_increase).sum(axis=0),
                    h_gt1_count,
                    out=np.full(basis_size, np.nan),
                    where=h_gt1_count > 0,
                ),
                "h_lt1_agreement": np.divide(
                    (predicted_decrease & ~empirical_increase).sum(axis=0),
                    h_lt1_count,
                    out=np.full(basis_size, np.nan),
                    where=h_lt1_count > 0,
                ),
            }))

            group_definitions: list[tuple[str, list[tuple[str, np.ndarray]]]] = [
                ("rank", rank_bin_masks(basis_size)),
            ]
            for group_type, definitions in group_definitions:
                for label, common_mask in definitions:
                    class_rows = []
                    for class_id, record in zip(classes, records):
                        metrics = class_group_metrics(
                            record, checkpoint_index, weight_index, common_mask
                        )
                        metrics["class_id"] = float(class_id)
                        class_rows.append(metrics)
                    bin_rows[group_type].append({
                        "checkpoint": checkpoint,
                        "sigma": CHECKPOINT_SIGMAS[checkpoint],
                        "stored_weight": float(weight),
                        "formula_gamma": float(weight - 1.0),
                        "bin": label,
                        **macro_and_ci(class_rows, args.bootstrap_reps, rng),
                    })

            for group_type, mask_function, value_name in (
                ("effect", effect_bin_masks, "predicted_std_change"),
                ("snr", snr_bin_masks, "variance_z"),
            ):
                labels = [label for label, _ in mask_function(np.zeros(basis_size))]
                for label_index, label in enumerate(labels):
                    class_rows = []
                    for class_id, record in zip(classes, records):
                        values = np.asarray(
                            record[value_name][checkpoint_index, weight_index], dtype=np.float64
                        )
                        mask = mask_function(values)[label_index][1]
                        metrics = class_group_metrics(
                            record, checkpoint_index, weight_index, mask
                        )
                        metrics["class_id"] = float(class_id)
                        class_rows.append(metrics)
                    bin_rows[group_type].append({
                        "checkpoint": checkpoint,
                        "sigma": CHECKPOINT_SIGMAS[checkpoint],
                        "stored_weight": float(weight),
                        "formula_gamma": float(weight - 1.0),
                        "bin": label,
                        **macro_and_ci(class_rows, args.bootstrap_reps, rng),
                    })

            for label, target_agreement in (("incorrect", False), ("correct", True)):
                class_rows = []
                for class_id, record in zip(classes, records):
                    mask = np.asarray(
                        record["variance_direction_agreement"][checkpoint_index, weight_index],
                        dtype=bool,
                    ) == target_agreement
                    metrics = class_group_metrics(
                        record, checkpoint_index, weight_index, mask
                    )
                    metrics["class_id"] = float(class_id)
                    class_rows.append(metrics)
                bin_rows["agreement"].append({
                    "checkpoint": checkpoint,
                    "sigma": CHECKPOINT_SIGMAS[checkpoint],
                    "stored_weight": float(weight),
                    "formula_gamma": float(weight - 1.0),
                    "bin": label,
                    **macro_and_ci(class_rows, args.bootstrap_reps, rng),
                })

    tables = args.input_root / "tables"
    write_csv(tables / "top10_effect_size.csv", pd.DataFrame(top10_rows))
    rank_summary = pd.concat(rank_frames, ignore_index=True)
    write_csv(
        tables / "all_pc_rank_summary.csv.gz", rank_summary, compressed=True
    )
    for group_type, rows in bin_rows.items():
        write_csv(tables / f"{group_type}_bin_summary.csv", pd.DataFrame(rows))

    summary = {
        "n_classes": len(classes),
        "classes": classes,
        "basis_size": basis_size,
        "weights": weights,
        "checkpoints": {x: CHECKPOINT_SIGMAS[x] for x in checkpoints},
        "top10_rows": len(top10_rows),
        "all_pc_rank_rows": len(rank_summary),
        "bootstrap_reps": args.bootstrap_reps,
        "outputs": {
            "top10_effect_size": tables / "top10_effect_size.csv",
            "all_pc_rank_summary": tables / "all_pc_rank_summary.csv.gz",
            "rank_bin_summary": tables / "rank_bin_summary.csv",
            "effect_bin_summary": tables / "effect_bin_summary.csv",
            "snr_bin_summary": tables / "snr_bin_summary.csv",
            "agreement_bin_summary": tables / "agreement_bin_summary.csv",
        },
        "source_hash": sha256_files(
            [HERE / "effect_common.py", HERE / "effect_aggregate.py"]
        ),
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(args.input_root / "summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    summary = aggregate(args)
    print(json.dumps({
        "n_classes": summary["n_classes"],
        "basis_size": summary["basis_size"],
        "elapsed_seconds": summary["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
