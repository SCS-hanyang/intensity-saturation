#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from common import (
    CHECKPOINTS,
    CHECKPOINT_SIGMAS,
    DENSE_WEIGHTS,
    RESULTS_ROOT,
    STATS_ROOT,
    atomic_json,
    discover_dense_classes,
    sha256_files,
)


HERE = Path('/path/to/workspace/Linear_CFG/edm/equation_accuracy/aggregate.py').parent
EPS = np.finfo(np.float64).tiny


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Aggregate all-eigenvector and top-10 equation-accuracy results.",
    )
    parser.add_argument("--stats-root", type=Path, default=STATS_ROOT)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--classes", type=int, nargs="*")
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--allow-partial", action="store_true")
    return parser.parse_args()


def finite(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones(np.asarray(arrays[0]).shape, dtype=bool)
    for array in arrays:
        mask &= np.isfinite(array)
    return mask


def safe_corr(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float:
    mask = finite(x, y)
    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    if method == "spearman":
        x = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
        y = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    return float(np.corrcoef(x, y)[0, 1])


def direction_metrics(predicted_increase: np.ndarray, empirical_increase: np.ndarray) -> dict[str, float]:
    pred = np.asarray(predicted_increase, dtype=bool)
    empirical = np.asarray(empirical_increase, dtype=bool)
    if pred.size == 0:
        return {key: float("nan") for key in (
            "direction_accuracy", "h_gt1_agreement", "h_lt1_agreement",
            "balanced_accuracy", "mcc",
        )} | {"n_modes": 0.0}
    tp = float(np.sum(pred & empirical))
    tn = float(np.sum(~pred & ~empirical))
    fp = float(np.sum(pred & ~empirical))
    fn = float(np.sum(~pred & empirical))
    h_gt1 = tp / (tp + fp) if tp + fp else float("nan")
    h_lt1 = tn / (tn + fn) if tn + fn else float("nan")
    recall_inc = tp / (tp + fn) if tp + fn else float("nan")
    recall_dec = tn / (tn + fp) if tn + fp else float("nan")
    ba = np.nanmean([recall_inc, recall_dec])
    denom = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 0.0))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else float("nan")
    return {
        "n_modes": float(pred.size),
        "direction_accuracy": (tp + tn) / pred.size,
        "h_gt1_agreement": h_gt1,
        "h_lt1_agreement": h_lt1,
        "balanced_accuracy": float(ba),
        "mcc": mcc,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def magnitude_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    mask = finite(x, y)
    x, y = np.asarray(x, dtype=np.float64)[mask], np.asarray(y, dtype=np.float64)[mask]
    if x.size == 0:
        return {key: float("nan") for key in (
            "pearson", "spearman", "log_mae", "log_rmse", "median_multiplicative_error",
            "theory_r2_zero", "calibration_slope", "calibration_intercept",
            "within_10pct", "within_20pct", "within_50pct",
        )} | {"n_magnitude": 0.0}
    error = y - x
    slope, intercept = (float("nan"), float("nan"))
    if x.size >= 2 and np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
    sse = float(np.square(error).sum())
    null_sse = float(np.square(y).sum())
    r2_zero = 1.0 - sse / max(null_sse, EPS)
    absolute = np.abs(error)
    return {
        "n_magnitude": float(x.size),
        "pearson": safe_corr(x, y),
        "spearman": safe_corr(x, y, "spearman"),
        "log_mae": float(absolute.mean()),
        "log_rmse": float(np.sqrt(np.square(error).mean())),
        "median_multiplicative_error": float(np.exp(np.median(absolute))),
        "theory_r2_zero": r2_zero,
        "calibration_slope": float(slope),
        "calibration_intercept": float(intercept),
        "within_10pct": float(np.mean(absolute <= math.log(1.10))),
        "within_20pct": float(np.mean(absolute <= math.log(1.20))),
        "within_50pct": float(np.mean(absolute <= math.log(1.50))),
    }


def variance_metrics(x: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    valid = finite(x, y)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    x_valid, y_valid = np.asarray(x)[valid], np.asarray(y)[valid]
    result = direction_metrics(x_valid > 0, y_valid > 0)
    result.update(magnitude_metrics(x_valid, y_valid))
    result["coverage"] = float(valid.mean()) if valid.size else float("nan")
    return result


def mean_metrics(delta: np.ndarray, movement: np.ndarray) -> dict[str, float]:
    valid = finite(delta, movement)
    d = np.asarray(delta, dtype=np.float64)[valid]
    m = np.asarray(movement, dtype=np.float64)[valid]
    if d.size == 0 or np.linalg.norm(d) == 0 or np.linalg.norm(m) == 0:
        return {key: float("nan") for key in (
            "signed_cosine", "energy_weighted_sign_agreement", "meaningful_sign_agreement",
            "profile_cosine", "js_divergence", "hellinger_distance", "abs_spearman",
            "empirical_shift_norm", "delta_norm", "profile_cosine_null_expectation",
        )}
    d_norm, m_norm = np.linalg.norm(d), np.linalg.norm(m)
    signed_cosine = float(np.dot(d, m) / (d_norm * m_norm))
    d_energy, m_energy = np.square(d), np.square(m)
    p, q = d_energy / d_energy.sum(), m_energy / m_energy.sum()
    same = np.signbit(d) == np.signbit(m)
    threshold = 0.01 * np.max(np.abs(d))
    meaningful = np.abs(d) >= threshold
    p_norm, q_norm = np.linalg.norm(p), np.linalg.norm(q)
    profile_cosine = float(np.dot(p, q) / max(p_norm * q_norm, EPS))
    mixture = 0.5 * (p + q)
    p_positive, q_positive = p > 0, q > 0
    js = 0.5 * np.sum(p[p_positive] * np.log(p[p_positive] / mixture[p_positive]))
    js += 0.5 * np.sum(q[q_positive] * np.log(q[q_positive] / mixture[q_positive]))
    hellinger = np.sqrt(0.5 * np.square(np.sqrt(p) - np.sqrt(q)).sum())
    null_expectation = 1.0 / (d.size * max(p_norm * q_norm, EPS))
    return {
        "n_mean_modes": float(d.size),
        "signed_cosine": signed_cosine,
        "energy_weighted_sign_agreement": float(d_energy[same].sum() / d_energy.sum()),
        "meaningful_sign_agreement": float(np.mean(same[meaningful])) if meaningful.any() else float("nan"),
        "profile_cosine": profile_cosine,
        "profile_cosine_null_expectation": float(null_expectation),
        "profile_cosine_above_null": profile_cosine - float(null_expectation),
        "js_divergence": float(js),
        "hellinger_distance": float(hellinger),
        "abs_spearman": safe_corr(np.abs(d), np.abs(m), "spearman"),
        "empirical_shift_norm": float(m_norm),
        "delta_norm": float(d_norm),
    }


def macro_and_ci(class_rows: list[dict[str, float]], reps: int, rng: np.random.Generator) -> dict[str, float]:
    excluded = {"class_id"}
    keys = sorted({key for row in class_rows for key in row if key not in excluded})
    matrix = np.array([[float(row.get(key, np.nan)) for key in keys] for row in class_rows], dtype=np.float64)
    result: dict[str, float] = {}
    with np.errstate(invalid="ignore"):
        macro = np.nanmean(matrix, axis=0)
    if reps > 0 and matrix.shape[0] > 0:
        indices = rng.integers(0, matrix.shape[0], size=(reps, matrix.shape[0]))
        with np.errstate(invalid="ignore"):
            draws = np.nanmean(matrix[indices], axis=1)
        lows, highs = np.nanquantile(draws, [0.025, 0.975], axis=0)
    else:
        lows = highs = np.full(len(keys), np.nan)
    for key, value, low, high in zip(keys, macro, lows, highs):
        result[f"{key}_macro"] = float(value)
        result[f"{key}_macro_ci_low"] = float(low)
        result[f"{key}_macro_ci_high"] = float(high)
    return result


def bootstrap_top10_ci(
    record: dict[str, np.ndarray], cp_index: int, weight_index: int,
    baseline_index: int, reps: int, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(record["block_counts"][cp_index, baseline_index], dtype=np.float64)
    valid_blocks = np.flatnonzero(counts > 0)
    if valid_blocks.size == 0:
        return np.full(10, np.nan), np.full(10, np.nan)
    block_n = valid_blocks.size
    multiplicity = rng.multinomial(block_n, np.full(block_n, 1.0 / block_n), size=reps)

    def variance_for(slot: int) -> np.ndarray:
        c = np.asarray(record["block_counts"][cp_index, slot, valid_blocks], dtype=np.float64)
        s = np.asarray(record["block_sum"][cp_index, slot, valid_blocks], dtype=np.float64)
        q = np.asarray(record["block_sumsq"][cp_index, slot, valid_blocks], dtype=np.float64)
        n = multiplicity @ c
        total = multiplicity @ s
        total_sq = multiplicity @ q
        return np.maximum((total_sq - np.square(total) / n[:, None]) / np.maximum(n[:, None] - 1, 1), 0.0)

    baseline = variance_for(baseline_index)
    guided = variance_for(weight_index)
    ratio = guided / np.maximum(baseline, EPS)
    return tuple(np.quantile(ratio, [0.025, 0.975], axis=0))


def load_records(args: argparse.Namespace) -> tuple[list[int], list[dict[str, np.ndarray]]]:
    expected = sorted(set(args.classes)) if args.classes else discover_dense_classes(args.stats_root, DENSE_WEIGHTS)
    records, classes = [], []
    for class_id in expected:
        path = args.results_root / "per_class" / f"class_{class_id}.npz"
        if not path.is_file():
            if args.allow_partial:
                continue
            raise FileNotFoundError(f"missing per-class output: {path}")
        with np.load(path, allow_pickle=False) as data:
            record = {key: data[key] for key in data.files}
        records.append(record)
        classes.append(class_id)
    if not records:
        raise RuntimeError("no per-class outputs found")
    return classes, records


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    temp = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def scalar_bootstrap_ci(
    values: np.ndarray, reps: int, rng: np.random.Generator,
    statistic: str = "mean",
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    function = np.nanmedian if statistic == "median" else np.nanmean
    point = float(function(values))
    if reps <= 0:
        return point, float("nan"), float("nan")
    indices = rng.integers(0, values.size, size=(reps, values.size))
    draws = function(values[indices], axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return point, float(low), float(high)


def aggregate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    rng = np.random.default_rng(args.seed)
    classes, records = load_records(args)
    weights = np.asarray(records[0]["weights"], dtype=np.float64)
    baseline_index = int(np.where(np.isclose(weights, 1.0))[0][0])
    checkpoint_names = [str(x) for x in records[0]["checkpoints"]]
    scopes = {"all": None, "top10": 10}

    top10_rows: list[dict[str, Any]] = []
    resolved_masks: dict[tuple[int, int, int], np.ndarray] = {}
    for class_pos, (class_id, record) in enumerate(zip(classes, records)):
        top = min(10, record["lambda_c"].size)
        for cp_index, checkpoint in enumerate(checkpoint_names):
            base_var = np.asarray(record["empirical_variance"][cp_index, baseline_index, :top], dtype=np.float64)
            base_mean = np.asarray(record["empirical_mean"][cp_index, baseline_index, :top], dtype=np.float64)
            for weight_index, weight in enumerate(weights):
                if weight_index == baseline_index:
                    continue
                lower, upper = bootstrap_top10_ci(
                    record, cp_index, weight_index, baseline_index, args.bootstrap_reps,
                    np.random.default_rng(args.seed + class_id * 1009 + cp_index * 97 + weight_index),
                )
                empirical_var = np.asarray(record["empirical_variance"][cp_index, weight_index, :top], dtype=np.float64)
                empirical_mean = np.asarray(record["empirical_mean"][cp_index, weight_index, :top], dtype=np.float64)
                var_ratio = empirical_var / np.maximum(base_var, EPS)
                std_ratio = np.sqrt(var_ratio)
                x = 0.5 * (weight - 1.0) * np.asarray(record["log_h"][cp_index, :top])
                mean_shift = empirical_mean - base_mean
                resolved = (lower[:top] > 1.0) | (upper[:top] < 1.0)
                resolved_masks[(class_pos, cp_index, weight_index)] = resolved
                for rank in range(top):
                    top10_rows.append({
                        "class_id": class_id,
                        "checkpoint": checkpoint,
                        "sigma": float(record["checkpoint_sigmas"][cp_index]),
                        "stored_weight": float(weight),
                        "formula_gamma": float(weight - 1.0),
                        "rank": rank + 1,
                        "lambda_c": float(record["lambda_c"][rank]),
                        "lambda_uc_projected": float(record["lambda_uc_projected"][rank]),
                        "h": float(np.exp(record["log_h"][cp_index, rank])),
                        "predicted_std_ratio": float(np.exp(x[rank])),
                        "predicted_variance_ratio": float(np.exp(2.0 * x[rank])),
                        "empirical_std_ratio": float(std_ratio[rank]),
                        "empirical_variance_ratio": float(var_ratio[rank]),
                        "variance_ratio_ci_low": float(lower[rank]),
                        "variance_ratio_ci_high": float(upper[rank]),
                        "variance_direction_resolved": int(resolved[rank]),
                        "variance_direction_agreement": int((x[rank] > 0) == (var_ratio[rank] > 1)),
                        "delta_pc": float(record["delta_pc"][rank]),
                        "empirical_mean_shift": float(mean_shift[rank]),
                        "mean_direction_agreement": int(
                            np.signbit(record["delta_pc"][rank]) == np.signbit(mean_shift[rank])
                        ),
                        "unconditional_eigenvector_leakage": float(record["leakage_top"][rank]),
                    })

    variance_summary: list[dict[str, Any]] = []
    variance_class_tables: dict[str, list[dict[str, Any]]] = {scope: [] for scope in scopes}
    mean_summary: list[dict[str, Any]] = []
    mean_class_tables: dict[str, list[dict[str, Any]]] = {scope: [] for scope in scopes}

    for scope, limit in scopes.items():
        for cp_index, checkpoint in enumerate(checkpoint_names):
            for weight_index, weight in enumerate(weights):
                if weight_index == baseline_index:
                    continue
                class_variance_rows: list[dict[str, float]] = []
                class_effect_rows: list[dict[str, float]] = []
                class_resolved_rows: list[dict[str, float]] = []
                class_mean_rows: list[dict[str, float]] = []
                pooled_x, pooled_y, pooled_delta, pooled_shift = [], [], [], []
                pooled_resolved = []
                for class_pos, (class_id, record) in enumerate(zip(classes, records)):
                    size = record["lambda_c"].size if limit is None else min(limit, record["lambda_c"].size)
                    sl = slice(0, size)
                    base_var = np.asarray(record["empirical_variance"][cp_index, baseline_index, sl], dtype=np.float64)
                    guided_var = np.asarray(record["empirical_variance"][cp_index, weight_index, sl], dtype=np.float64)
                    empirical_std_ratio = np.sqrt(guided_var / np.maximum(base_var, EPS))
                    x = 0.5 * (weight - 1.0) * np.asarray(record["log_h"][cp_index, sl], dtype=np.float64)
                    y = np.log(np.maximum(empirical_std_ratio, EPS))
                    all_metrics = variance_metrics(x, y)
                    all_metrics["class_id"] = float(class_id)
                    class_variance_rows.append(all_metrics)
                    effect_metrics = variance_metrics(x, y, np.abs(x) >= math.log(1.02))
                    effect_metrics["class_id"] = float(class_id)
                    class_effect_rows.append(effect_metrics)
                    if scope == "top10":
                        resolved = resolved_masks[(class_pos, cp_index, weight_index)][:size]
                        resolved_metrics = variance_metrics(x, y, resolved)
                        resolved_metrics["class_id"] = float(class_id)
                        class_resolved_rows.append(resolved_metrics)
                        pooled_resolved.append(resolved)
                    base_mean = np.asarray(record["empirical_mean"][cp_index, baseline_index, sl], dtype=np.float64)
                    guided_mean = np.asarray(record["empirical_mean"][cp_index, weight_index, sl], dtype=np.float64)
                    delta = np.asarray(record["delta_pc"][sl], dtype=np.float64)
                    movement = guided_mean - base_mean
                    mm = mean_metrics(delta, movement)
                    mm["class_id"] = float(class_id)
                    class_mean_rows.append(mm)
                    pooled_x.append(x); pooled_y.append(y)
                    pooled_delta.append(delta); pooled_shift.append(movement)

                    variance_class_tables[scope].append({
                        "scope": scope, "class_id": class_id, "checkpoint": checkpoint,
                        "stored_weight": float(weight), "formula_gamma": float(weight - 1.0), **all_metrics,
                    })
                    mean_class_tables[scope].append({
                        "scope": scope, "class_id": class_id, "checkpoint": checkpoint,
                        "stored_weight": float(weight), "formula_gamma": float(weight - 1.0), **mm,
                    })

                pooled_x_array, pooled_y_array = np.concatenate(pooled_x), np.concatenate(pooled_y)
                row: dict[str, Any] = {
                    "scope": scope,
                    "checkpoint": checkpoint,
                    "sigma": CHECKPOINT_SIGMAS[checkpoint],
                    "stored_weight": float(weight),
                    "formula_gamma": float(weight - 1.0),
                    "subset": "all_modes",
                    **{f"{k}_micro": v for k, v in variance_metrics(pooled_x_array, pooled_y_array).items()},
                    **macro_and_ci(class_variance_rows, args.bootstrap_reps, rng),
                }
                variance_summary.append(row)
                variance_summary.append({
                    "scope": scope,
                    "checkpoint": checkpoint,
                    "sigma": CHECKPOINT_SIGMAS[checkpoint],
                    "stored_weight": float(weight),
                    "formula_gamma": float(weight - 1.0),
                    "subset": "predicted_std_change_ge_2pct",
                    **{f"{k}_micro": v for k, v in variance_metrics(
                        pooled_x_array, pooled_y_array, np.abs(pooled_x_array) >= math.log(1.02)
                    ).items()},
                    **macro_and_ci(class_effect_rows, args.bootstrap_reps, rng),
                })
                if scope == "top10":
                    resolved_array = np.concatenate(pooled_resolved)
                    variance_summary.append({
                        "scope": scope,
                        "checkpoint": checkpoint,
                        "sigma": CHECKPOINT_SIGMAS[checkpoint],
                        "stored_weight": float(weight),
                        "formula_gamma": float(weight - 1.0),
                        "subset": "bootstrap_resolved",
                        **{f"{k}_micro": v for k, v in variance_metrics(
                            pooled_x_array, pooled_y_array, resolved_array
                        ).items()},
                        **macro_and_ci(class_resolved_rows, args.bootstrap_reps, rng),
                    })

                pooled_delta_array = np.concatenate(pooled_delta)
                pooled_shift_array = np.concatenate(pooled_shift)
                mean_summary.append({
                    "scope": scope,
                    "checkpoint": checkpoint,
                    "sigma": CHECKPOINT_SIGMAS[checkpoint],
                    "stored_weight": float(weight),
                    "formula_gamma": float(weight - 1.0),
                    **{f"{k}_micro": v for k, v in mean_metrics(
                        pooled_delta_array, pooled_shift_array
                    ).items()},
                    **macro_and_ci(class_mean_rows, args.bootstrap_reps, rng),
                })

    tables = args.results_root / "tables"
    top10_frame = pd.DataFrame(top10_rows)
    top10_rank_summary: list[dict[str, Any]] = []
    for (checkpoint, weight, rank), group in top10_frame.groupby(
        ["checkpoint", "stored_weight", "rank"], sort=True
    ):
        x = np.log(group["predicted_std_ratio"].to_numpy(dtype=np.float64))
        y = np.log(group["empirical_std_ratio"].to_numpy(dtype=np.float64))
        agreement = group["variance_direction_agreement"].to_numpy(dtype=np.float64)
        resolved = group["variance_direction_resolved"].to_numpy(dtype=bool)
        mean_agreement = group["mean_direction_agreement"].to_numpy(dtype=np.float64)
        absolute_log_error = np.abs(y - x)
        direction, direction_low, direction_high = scalar_bootstrap_ci(
            agreement, args.bootstrap_reps, rng
        )
        resolved_accuracy, resolved_low, resolved_high = scalar_bootstrap_ci(
            agreement[resolved], args.bootstrap_reps, rng
        )
        median_error, median_error_low, median_error_high = scalar_bootstrap_ci(
            np.exp(absolute_log_error), args.bootstrap_reps, rng, "median"
        )
        mean_direction, mean_direction_low, mean_direction_high = scalar_bootstrap_ci(
            mean_agreement, args.bootstrap_reps, rng
        )
        top10_rank_summary.append({
            "checkpoint": checkpoint,
            "sigma": CHECKPOINT_SIGMAS[str(checkpoint)],
            "stored_weight": float(weight),
            "formula_gamma": float(weight - 1.0),
            "rank": int(rank),
            "n_classes": len(group),
            "direction_accuracy": direction,
            "direction_accuracy_ci_low": direction_low,
            "direction_accuracy_ci_high": direction_high,
            "resolved_coverage": float(resolved.mean()),
            "resolved_direction_accuracy": resolved_accuracy,
            "resolved_direction_accuracy_ci_low": resolved_low,
            "resolved_direction_accuracy_ci_high": resolved_high,
            "spearman_across_classes": safe_corr(x, y, "spearman"),
            "median_multiplicative_error": median_error,
            "median_multiplicative_error_ci_low": median_error_low,
            "median_multiplicative_error_ci_high": median_error_high,
            "mean_direction_accuracy": mean_direction,
            "mean_direction_accuracy_ci_low": mean_direction_low,
            "mean_direction_accuracy_ci_high": mean_direction_high,
            "mean_unconditional_eigenvector_leakage": float(
                group["unconditional_eigenvector_leakage"].mean()
            ),
        })

    write_csv(tables / "top10_per_mode.csv", top10_rows)
    write_csv(tables / "top10_rank_summary.csv", top10_rank_summary)
    write_csv(tables / "variance_summary.csv", variance_summary)
    write_csv(tables / "mean_summary.csv", mean_summary)
    write_csv(tables / "variance_class_weight_all.csv", variance_class_tables["all"])
    write_csv(tables / "variance_class_weight_top10.csv", variance_class_tables["top10"])
    write_csv(tables / "mean_class_weight_all.csv", mean_class_tables["all"])
    write_csv(tables / "mean_class_weight_top10.csv", mean_class_tables["top10"])

    summary = {
        "scope": {
            "classes": classes,
            "n_classes": len(classes),
            "weights": weights,
            "formula_gamma": weights - 1.0,
            "checkpoints": {x: CHECKPOINT_SIGMAS[x] for x in checkpoint_names},
            "all_eigenvectors": int(records[0]["lambda_c"].size),
            "top_eigenvectors": 10,
            "bootstrap_reps": args.bootstrap_reps,
            "guidance_mapping": "stored D_uc+w(D_c-D_uc) = D_c+(w-1)(D_c-D_uc)",
        },
        "outputs": {
            "variance_summary": tables / "variance_summary.csv",
            "mean_summary": tables / "mean_summary.csv",
            "top10_per_mode": tables / "top10_per_mode.csv",
            "top10_rank_summary": tables / "top10_rank_summary.csv",
            "per_class_full_arrays": args.results_root / "per_class",
        },
        "elapsed_seconds": time.time() - started,
        "source_hash": sha256_files([HERE / "common.py", HERE / "aggregate.py"]),
    }
    atomic_json(args.results_root / "summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    summary = aggregate(args)
    print(json.dumps({"n_classes": summary["scope"]["n_classes"],
                      "elapsed_seconds": summary["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
