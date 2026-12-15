#!/usr/bin/env python3
"""Aggregate projection-to-RIS relationships across classes and seeds."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/aggregate.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
N_PIXELS = 64 * 64
PRIMARY_ALPHA = 0.95
PRIMARY_TAU = 0.20
TAIL_THRESHOLDS = (1.5, 2.0, 2.5, 3.0)
CENTER_THRESHOLD = 1.0
TOP_RANKS = (1, 2, 3, 4, 5)
SIGNED_EDGES = np.asarray(
    [-np.inf, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0,
     0.5, 1.0, 1.5, 2.0, 2.5, 3.0, np.inf],
    dtype=np.float64,
)
COMBINED_EDGES = {
    "top5_max": np.asarray([0.0, 1.0, 1.5, 2.0, 2.5, 3.0, np.inf]),
    "top5_l2": np.asarray([0.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, np.inf]),
}
COMBINED_THRESHOLDS = {
    "top5_max": (1.5, 2.0, 2.5, 3.0),
    "top5_l2": (2.0, 2.5, 3.0, 3.5, 4.0),
}
COMBINED_CENTER = {"top5_max": 1.0, "top5_l2": 1.5}


@dataclass(frozen=True)
class ClassPayload:
    class_idx: int
    seeds: np.ndarray
    z_top: np.ndarray
    z_lower: np.ndarray
    z_random: np.ndarray
    top_ranks: np.ndarray
    lower_ranks: np.ndarray
    coverage: np.ndarray
    event: np.ndarray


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


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    stops = np.r_[starts[1:], values.size]
    sorted_ranks = np.empty(values.size, dtype=np.float64)
    for start, stop in zip(starts, stops, strict=True):
        sorted_ranks[start:stop] = 0.5 * (start + stop - 1) + 1.0
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = np.asarray(x, dtype=np.float64) - np.mean(x)
    y_centered = np.asarray(y, dtype=np.float64) - np.mean(y)
    denominator = math.sqrt(float(np.sum(x_centered**2) * np.sum(y_centered**2)))
    if denominator == 0.0:
        return math.nan
    return float(np.sum(x_centered * y_centered) / denominator)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(x), rankdata(y))


def safe_percentile(values: np.ndarray, percentile: float) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(np.percentile(finite, percentile)) if finite.size else math.nan


def binary_auc(score: np.ndarray, outcome: np.ndarray) -> float:
    outcome = np.asarray(outcome, dtype=bool)
    n_positive = int(outcome.sum())
    n_negative = int(outcome.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        return math.nan
    ranks = rankdata(score)
    rank_sum = float(ranks[outcome].sum())
    return (rank_sum - n_positive * (n_positive + 1) / 2.0) / (
        n_positive * n_negative
    )


def fit_u_shape(z: np.ndarray, outcome: np.ndarray) -> tuple[float, float, float, int]:
    """Fit logit P(Y=1) = intercept + beta_z z + beta_z2 (z^2 - 1)."""
    y = np.asarray(outcome, dtype=np.float64)
    if y.min() == y.max():
        return math.nan, math.nan, math.nan, 0
    z = np.asarray(z, dtype=np.float64)
    design = np.column_stack([np.ones(z.size), z, z**2 - 1.0])
    coefficients = np.zeros(3, dtype=np.float64)
    penalty = np.diag([0.0, 1e-6, 1e-6])
    converged = 0
    for _ in range(100):
        eta = np.clip(design @ coefficients, -30.0, 30.0)
        probability = 1.0 / (1.0 + np.exp(-eta))
        weight = np.maximum(probability * (1.0 - probability), 1e-9)
        gradient = design.T @ (y - probability) - penalty @ coefficients
        information = design.T @ (weight[:, None] * design) + penalty
        try:
            step = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError:
            break
        coefficients += step
        if float(np.max(np.abs(step))) < 1e-8:
            converged = 1
            break
    return float(coefficients[0]), float(coefficients[1]), float(coefficients[2]), converged


def risk_metrics(
    magnitude: np.ndarray,
    event: np.ndarray,
    threshold: float,
    center_threshold: float = CENTER_THRESHOLD,
) -> dict[str, float]:
    magnitude = np.asarray(magnitude, dtype=np.float64)
    event = np.asarray(event, dtype=bool)
    tail = magnitude > float(threshold)
    center = magnitude <= float(center_threshold)
    n_tail = int(tail.sum())
    n_center = int(center.sum())
    e_tail = int((tail & event).sum())
    e_center = int((center & event).sum())
    total_events = int(event.sum())
    risk_tail = e_tail / n_tail if n_tail else math.nan
    risk_center = e_center / n_center if n_center else math.nan
    corrected_tail = (e_tail + 0.5) / (n_tail + 1.0)
    corrected_center = (e_center + 0.5) / (n_center + 1.0)
    odds_tail = (e_tail + 0.5) / (n_tail - e_tail + 0.5)
    odds_center = (e_center + 0.5) / (n_center - e_center + 0.5)
    return {
        "threshold": float(threshold),
        "center_threshold": float(center_threshold),
        "n_tail": n_tail,
        "n_center": n_center,
        "event_tail": e_tail,
        "event_center": e_center,
        "risk_tail": risk_tail,
        "risk_center": risk_center,
        "risk_ratio": corrected_tail / corrected_center,
        "odds_ratio": odds_tail / odds_center,
        "tail_recall": e_tail / total_events if total_events else math.nan,
        "tail_precision": risk_tail,
        "base_event_rate": float(event.mean()),
    }


def load_payload(
    path: Path,
    alpha: float,
    tau: float,
    mask_definition: str = "absolute",
) -> ClassPayload:
    with np.load(path) as data:
        alphas = data["alphas"].astype(np.float64)
        alpha_index = int(np.argmin(np.abs(alphas - float(alpha))))
        if not math.isclose(float(alphas[alpha_index]), float(alpha), abs_tol=1e-12):
            raise ValueError(f"{path} lacks alpha={alpha}")
        count_key = f"{mask_definition}_count"
        if count_key not in data.files:
            raise ValueError(f"{path} lacks {count_key}")
        coverage = data[count_key][alpha_index].astype(np.float64) / N_PIXELS
        return ClassPayload(
            class_idx=int(data["class_idx"]),
            seeds=data["seed_values"].astype(np.int64),
            z_top=data["z_top"].astype(np.float64),
            z_lower=data["z_lower"].astype(np.float64),
            z_random=data["z_random"].astype(np.float64),
            top_ranks=data["top_ranks"].astype(np.int64),
            lower_ranks=data["lower_ranks"].astype(np.int64),
            coverage=coverage,
            event=coverage >= float(tau),
        )


def load_all(
    results_root: Path,
    alpha: float,
    tau: float,
    mask_definition: str = "absolute",
) -> list[ClassPayload]:
    paths = sorted((results_root / "raw").glob("class_*.npz"))
    if len(paths) == 0:
        raise FileNotFoundError(f"no raw files under {results_root / 'raw'}")
    payloads = [load_payload(path, alpha, tau, mask_definition) for path in paths]
    reference_seeds = payloads[0].seeds
    for payload in payloads[1:]:
        if not np.array_equal(payload.seeds, reference_seeds):
            raise ValueError("classes use different seed arrays")
        if not np.array_equal(payload.top_ranks, payloads[0].top_ranks):
            raise ValueError("classes use different top ranks")
        if not np.array_equal(payload.lower_ranks, payloads[0].lower_ranks):
            raise ValueError("classes use different lower ranks")
    return payloads


def iter_direction_sets(payload: ClassPayload) -> Iterable[tuple[str, np.ndarray, np.ndarray]]:
    yield "top", payload.top_ranks, payload.z_top
    yield "lower", payload.lower_ranks, payload.z_lower
    yield "random", np.arange(1, payload.z_random.shape[1] + 1), payload.z_random


def per_class_metrics(payloads: Sequence[ClassPayload]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    tail_rows: list[dict[str, Any]] = []
    for payload in payloads:
        for direction_set, ranks, values in iter_direction_sets(payload):
            for slot, rank in enumerate(ranks):
                z = values[:, slot]
                intercept, beta_z, beta_z2, converged = fit_u_shape(z, payload.event)
                row = {
                    "class_idx": payload.class_idx,
                    "direction_set": direction_set,
                    "rank": int(rank),
                    "n_samples": z.size,
                    "mean_coverage": float(payload.coverage.mean()),
                    "event_rate": float(payload.event.mean()),
                    "spearman_abs_coverage": spearman(np.abs(z), payload.coverage),
                    "auc_abs_event": binary_auc(np.abs(z), payload.event),
                    "logit_intercept": intercept,
                    "logit_beta_z": beta_z,
                    "logit_beta_z2": beta_z2,
                    "logit_converged": converged,
                }
                metric_rows.append(row)
                for threshold in TAIL_THRESHOLDS:
                    tail_rows.append(
                        {
                            "class_idx": payload.class_idx,
                            "direction_set": direction_set,
                            "rank": int(rank),
                            **risk_metrics(np.abs(z), payload.event, threshold),
                        }
                    )
    return pd.DataFrame(metric_rows), pd.DataFrame(tail_rows)


def bin_rows(
    payloads: Sequence[ClassPayload],
    direction_set: str,
    ranks: np.ndarray,
    getter: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for payload in payloads:
        values = getattr(payload, getter)
        for slot, rank in enumerate(ranks):
            z = values[:, slot]
            bin_index = np.digitize(z, SIGNED_EDGES[1:-1], right=False)
            for index in range(SIGNED_EDGES.size - 1):
                selected = bin_index == index
                count = int(selected.sum())
                rows.append(
                    {
                        "class_idx": payload.class_idx,
                        "direction_set": direction_set,
                        "rank": int(rank),
                        "bin_index": index,
                        "bin_left": SIGNED_EDGES[index],
                        "bin_right": SIGNED_EDGES[index + 1],
                        "n_samples": count,
                        "mean_z": float(z[selected].mean()) if count else math.nan,
                        "mean_coverage": float(payload.coverage[selected].mean())
                        if count
                        else math.nan,
                        "event_rate": float(payload.event[selected].mean())
                        if count
                        else math.nan,
                    }
                )
    return pd.DataFrame(rows)


def class_bootstrap_summary(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
    metrics: Sequence[str],
    repetitions: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_key: str | list[str] = (
        group_columns[0] if len(group_columns) == 1 else list(group_columns)
    )
    for keys, group in frame.groupby(group_key, sort=True, observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_columns, keys, strict=True))
        for metric in metrics:
            values = group[metric].to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            row[f"{metric}_mean"] = float(np.mean(finite)) if finite.size else math.nan
            row[f"{metric}_median"] = float(np.median(finite)) if finite.size else math.nan
            row[f"{metric}_p10"] = float(np.percentile(finite, 10)) if finite.size else math.nan
            row[f"{metric}_p90"] = float(np.percentile(finite, 90)) if finite.size else math.nan
            if finite.size and repetitions > 0:
                samples = rng.choice(
                    finite, size=(repetitions, finite.size), replace=True
                ).mean(axis=1)
                row[f"{metric}_ci_low"] = float(np.percentile(samples, 2.5))
                row[f"{metric}_ci_high"] = float(np.percentile(samples, 97.5))
            else:
                row[f"{metric}_ci_low"] = math.nan
                row[f"{metric}_ci_high"] = math.nan
        row["n_classes"] = int(group["class_idx"].nunique()) if "class_idx" in group else len(group)
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_bin_estimates(
    z: np.ndarray,
    coverage: np.ndarray,
    event: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_ranks = z.shape[2]
    n_bins = SIGNED_EDGES.size - 1
    counts = np.zeros((n_ranks, n_bins), dtype=np.int64)
    mean_z = np.full((n_ranks, n_bins), np.nan)
    mean_coverage = np.full((n_ranks, n_bins), np.nan)
    event_rate = np.full((n_ranks, n_bins), np.nan)
    for rank in range(n_ranks):
        values = z[:, :, rank].reshape(-1)
        coverage_flat = coverage.reshape(-1)
        event_flat = event.reshape(-1)
        indices = np.digitize(values, SIGNED_EDGES[1:-1], right=False)
        counts[rank] = np.bincount(indices, minlength=n_bins)
        for bin_index in range(n_bins):
            selected = indices == bin_index
            if np.any(selected):
                mean_z[rank, bin_index] = float(values[selected].mean())
                mean_coverage[rank, bin_index] = float(coverage_flat[selected].mean())
                event_rate[rank, bin_index] = float(event_flat[selected].mean())
    return counts, mean_z, mean_coverage, event_rate


def two_way_bootstrap(
    payloads: Sequence[ClassPayload],
    repetitions: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    z = np.stack([payload.z_top for payload in payloads], axis=0)
    coverage = np.stack([payload.coverage for payload in payloads], axis=0)
    event = np.stack([payload.event for payload in payloads], axis=0)
    n_classes, n_seeds, n_ranks = z.shape
    n_bins = SIGNED_EDGES.size - 1
    n_thresholds = len(TAIL_THRESHOLDS)

    counts, mean_z, coverage_point, event_point = pooled_bin_estimates(z, coverage, event)
    coverage_boot = np.full((repetitions, n_ranks, n_bins), np.nan, dtype=np.float32)
    event_boot = np.full_like(coverage_boot, np.nan)
    risk_ratio_boot = np.full((repetitions, n_ranks, n_thresholds), np.nan, dtype=np.float32)
    odds_ratio_boot = np.full_like(risk_ratio_boot, np.nan)

    combined_names = tuple(COMBINED_THRESHOLDS)
    combined_rr_boot: dict[str, np.ndarray] = {
        name: np.full((repetitions, len(COMBINED_THRESHOLDS[name])), np.nan, dtype=np.float32)
        for name in combined_names
    }

    for repetition in range(repetitions):
        class_indices = rng.integers(0, n_classes, size=n_classes)
        seed_indices = rng.integers(0, n_seeds, size=n_seeds)
        sampled_z = z[class_indices][:, seed_indices, :]
        sampled_coverage = coverage[class_indices][:, seed_indices]
        sampled_event = event[class_indices][:, seed_indices]
        coverage_flat = sampled_coverage.reshape(-1)
        event_flat = sampled_event.reshape(-1)

        for rank in range(n_ranks):
            values = sampled_z[:, :, rank].reshape(-1)
            indices = np.digitize(values, SIGNED_EDGES[1:-1], right=False)
            bin_count = np.bincount(indices, minlength=n_bins).astype(np.float64)
            coverage_sum = np.bincount(
                indices, weights=coverage_flat, minlength=n_bins
            )
            event_sum = np.bincount(indices, weights=event_flat, minlength=n_bins)
            valid = bin_count > 0
            coverage_boot[repetition, rank, valid] = (
                coverage_sum[valid] / bin_count[valid]
            )
            event_boot[repetition, rank, valid] = event_sum[valid] / bin_count[valid]
            magnitude = np.abs(values)
            for threshold_index, threshold in enumerate(TAIL_THRESHOLDS):
                metrics = risk_metrics(magnitude, event_flat, threshold)
                risk_ratio_boot[repetition, rank, threshold_index] = metrics["risk_ratio"]
                odds_ratio_boot[repetition, rank, threshold_index] = metrics["odds_ratio"]

        combined = {
            "top5_max": np.max(np.abs(sampled_z), axis=2).reshape(-1),
            "top5_l2": np.sqrt(np.sum(sampled_z**2, axis=2)).reshape(-1),
        }
        for name, values in combined.items():
            for threshold_index, threshold in enumerate(COMBINED_THRESHOLDS[name]):
                center = COMBINED_CENTER[name]
                metrics = risk_metrics(values, event_flat, threshold, center)
                combined_rr_boot[name][repetition, threshold_index] = metrics["risk_ratio"]

    curve_rows: list[dict[str, Any]] = []
    for rank in range(n_ranks):
        for bin_index in range(n_bins):
            curve_rows.append(
                {
                    "rank": int(payloads[0].top_ranks[rank]),
                    "bin_index": bin_index,
                    "bin_left": SIGNED_EDGES[bin_index],
                    "bin_right": SIGNED_EDGES[bin_index + 1],
                    "n_samples": int(counts[rank, bin_index]),
                    "mean_z": mean_z[rank, bin_index],
                    "mean_coverage": coverage_point[rank, bin_index],
                    "mean_coverage_ci_low": safe_percentile(
                        coverage_boot[:, rank, bin_index], 2.5
                    ),
                    "mean_coverage_ci_high": safe_percentile(
                        coverage_boot[:, rank, bin_index], 97.5
                    ),
                    "event_rate": event_point[rank, bin_index],
                    "event_rate_ci_low": safe_percentile(
                        event_boot[:, rank, bin_index], 2.5
                    ),
                    "event_rate_ci_high": safe_percentile(
                        event_boot[:, rank, bin_index], 97.5
                    ),
                }
            )

    z_flat = z.reshape(-1, n_ranks)
    event_flat = event.reshape(-1)
    tail_rows: list[dict[str, Any]] = []
    for rank in range(n_ranks):
        for threshold_index, threshold in enumerate(TAIL_THRESHOLDS):
            metrics = risk_metrics(np.abs(z_flat[:, rank]), event_flat, threshold)
            tail_rows.append(
                {
                    "rank": int(payloads[0].top_ranks[rank]),
                    **metrics,
                    "risk_ratio_ci_low": float(
                        np.nanpercentile(risk_ratio_boot[:, rank, threshold_index], 2.5)
                    ),
                    "risk_ratio_ci_high": float(
                        np.nanpercentile(risk_ratio_boot[:, rank, threshold_index], 97.5)
                    ),
                    "odds_ratio_ci_low": float(
                        np.nanpercentile(odds_ratio_boot[:, rank, threshold_index], 2.5)
                    ),
                    "odds_ratio_ci_high": float(
                        np.nanpercentile(odds_ratio_boot[:, rank, threshold_index], 97.5)
                    ),
                }
            )

    combined_rows: list[dict[str, Any]] = []
    combined_point = {
        "top5_max": np.max(np.abs(z), axis=2).reshape(-1),
        "top5_l2": np.sqrt(np.sum(z**2, axis=2)).reshape(-1),
    }
    for name, values in combined_point.items():
        center = COMBINED_CENTER[name]
        for threshold_index, threshold in enumerate(COMBINED_THRESHOLDS[name]):
            metrics = risk_metrics(values, event_flat, threshold, center)
            combined_rows.append(
                {
                    "score": name,
                    **metrics,
                    "risk_ratio_ci_low": float(
                        np.nanpercentile(combined_rr_boot[name][:, threshold_index], 2.5)
                    ),
                    "risk_ratio_ci_high": float(
                        np.nanpercentile(combined_rr_boot[name][:, threshold_index], 97.5)
                    ),
                }
            )
    return pd.DataFrame(curve_rows), pd.DataFrame(tail_rows), pd.DataFrame(combined_rows)


def combined_bin_rows(payloads: Sequence[ClassPayload]) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_class_rows: list[dict[str, Any]] = []
    for payload in payloads:
        scores = {
            "top5_max": np.max(np.abs(payload.z_top), axis=1),
            "top5_l2": np.sqrt(np.sum(payload.z_top**2, axis=1)),
        }
        for name, values in scores.items():
            edges = COMBINED_EDGES[name]
            indices = np.digitize(values, edges[1:-1], right=False)
            for bin_index in range(edges.size - 1):
                selected = indices == bin_index
                count = int(selected.sum())
                per_class_rows.append(
                    {
                        "class_idx": payload.class_idx,
                        "score": name,
                        "bin_index": bin_index,
                        "bin_left": edges[bin_index],
                        "bin_right": edges[bin_index + 1],
                        "n_samples": count,
                        "mean_score": float(values[selected].mean()) if count else math.nan,
                        "mean_coverage": float(payload.coverage[selected].mean())
                        if count
                        else math.nan,
                        "event_rate": float(payload.event[selected].mean())
                        if count
                        else math.nan,
                    }
                )
    per_class = pd.DataFrame(per_class_rows)
    summary_rows: list[dict[str, Any]] = []
    for keys, group in per_class.groupby(["score", "bin_index"], sort=True):
        score, bin_index = keys
        summary_rows.append(
            {
                "score": score,
                "bin_index": bin_index,
                "bin_left": float(group["bin_left"].iloc[0]),
                "bin_right": float(group["bin_right"].iloc[0]),
                "n_samples": int(group["n_samples"].sum()),
                "mean_score": float(np.average(
                    group["mean_score"].fillna(0.0), weights=group["n_samples"]
                )),
                "mean_coverage": float(np.average(
                    group["mean_coverage"].fillna(0.0), weights=group["n_samples"]
                )),
                "event_rate": float(np.average(
                    group["event_rate"].fillna(0.0), weights=group["n_samples"]
                )),
            }
        )
    return per_class, pd.DataFrame(summary_rows)


def permutation_control(
    payloads: Sequence[ClassPayload],
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for payload in payloads:
        coverage_rank = rankdata(payload.coverage)
        for slot, rank in enumerate(payload.top_ranks):
            magnitude = np.abs(payload.z_top[:, slot])
            magnitude_rank = rankdata(magnitude)
            observed_spearman = pearson(magnitude_rank, coverage_rank)
            observed_risk = risk_metrics(magnitude, payload.event, 2.0)["risk_ratio"]
            permuted_spearman: list[float] = []
            permuted_risk: list[float] = []
            for _ in range(repetitions):
                permutation = rng.permutation(magnitude.size)
                permuted_spearman.append(pearson(magnitude_rank, coverage_rank[permutation]))
                permuted_risk.append(
                    risk_metrics(magnitude, payload.event[permutation], 2.0)["risk_ratio"]
                )
            rows.append(
                {
                    "class_idx": payload.class_idx,
                    "rank": int(rank),
                    "observed_spearman": observed_spearman,
                    "permuted_spearman_mean": float(np.mean(permuted_spearman)),
                    "permuted_spearman_p025": float(np.percentile(permuted_spearman, 2.5)),
                    "permuted_spearman_p975": float(np.percentile(permuted_spearman, 97.5)),
                    "observed_risk_ratio_t2": observed_risk,
                    "permuted_risk_ratio_t2_mean": float(np.mean(permuted_risk)),
                    "permuted_risk_ratio_t2_p025": float(np.percentile(permuted_risk, 2.5)),
                    "permuted_risk_ratio_t2_p975": float(np.percentile(permuted_risk, 97.5)),
                    "n_permutations": repetitions,
                }
            )
    return pd.DataFrame(rows)


def sensitivity_summary(
    results_root: Path,
    alphas: Sequence[float],
    taus: Sequence[float],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for mask_definition in ("absolute", "same_sign"):
        for alpha in alphas:
            payloads = load_all(results_root, alpha, taus[0], mask_definition)
            for tau in taus:
                for payload in payloads:
                    event = payload.coverage >= tau
                    for slot, rank in enumerate(payload.top_ranks):
                        magnitude = np.abs(payload.z_top[:, slot])
                        tail = risk_metrics(magnitude, event, 2.0)
                        rows.append(
                            {
                                "mask_definition": mask_definition,
                                "alpha": alpha,
                                "tau": tau,
                                "class_idx": payload.class_idx,
                                "rank": int(rank),
                                "mean_coverage": float(payload.coverage.mean()),
                                "event_rate": float(event.mean()),
                                "spearman_abs_coverage": spearman(
                                    magnitude, payload.coverage
                                ),
                                "risk_ratio_t2": tail["risk_ratio"],
                                "tail_recall_t2": tail["tail_recall"],
                            }
                        )
    frame = pd.DataFrame(rows)
    aggregate_rows: list[dict[str, Any]] = []
    for keys, group in frame.groupby(
        ["mask_definition", "alpha", "tau", "rank"], sort=True
    ):
        mask_definition, alpha, tau, rank = keys
        row: dict[str, Any] = {
            "mask_definition": mask_definition,
            "alpha": alpha,
            "tau": tau,
            "rank": rank,
            "n_classes": int(group["class_idx"].nunique()),
        }
        for metric in (
            "mean_coverage",
            "event_rate",
            "spearman_abs_coverage",
            "risk_ratio_t2",
            "tail_recall_t2",
        ):
            values = group[metric].to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(np.nanmean(values))
            row[f"{metric}_p10"] = float(np.nanpercentile(values, 10))
            row[f"{metric}_p90"] = float(np.nanpercentile(values, 90))
        aggregate_rows.append(row)
    return pd.DataFrame(aggregate_rows)


def write_summary(
    path: Path,
    payloads: Sequence[ClassPayload],
    direction_summary: pd.DataFrame,
    tail_summary: pd.DataFrame,
    combined_summary: pd.DataFrame,
    alpha: float,
    tau: float,
) -> None:
    top = direction_summary[direction_summary["direction_set"] == "top"].sort_values("rank")
    tail_t2 = tail_summary[np.isclose(tail_summary["threshold"], 2.0)].sort_values("rank")
    max_t2 = combined_summary[
        (combined_summary["score"] == "top5_max")
        & np.isclose(combined_summary["threshold"], 2.0)
    ]
    lines = [
        "# Initial-noise projection and RIS summary",
        "",
        f"- Classes: {len(payloads)}",
        f"- Samples per class: {payloads[0].seeds.size}",
        f"- Total paired samples: {len(payloads) * payloads[0].seeds.size}",
        f"- RIS alpha: {alpha:g}",
        f"- Severe-event coverage threshold: {tau:g}",
        "",
        "## Top-eigenvector effects",
        "",
        "| rank | macro Spearman | macro squared-logit coefficient | "
        "pooled tail risk ratio at abs(z) > 2 | 95% CI |",
        "|---:|---:|---:|---:|---:|",
    ]
    for _, row in top.iterrows():
        rank = int(row["rank"])
        tail_row = tail_t2[tail_t2["rank"] == rank].iloc[0]
        lines.append(
            f"| {rank} | {row['spearman_abs_coverage_mean']:.4f} | "
            f"{row['logit_beta_z2_mean']:.4f} | {tail_row['risk_ratio']:.3f} | "
            f"[{tail_row['risk_ratio_ci_low']:.3f}, {tail_row['risk_ratio_ci_high']:.3f}] |"
        )
    lines.extend(["", "## Combined top-5 tail", ""])
    if len(max_t2):
        row = max_t2.iloc[0]
        lines.append(
            f"For max_i |z_i| > 2, the severe-event risk ratio is {row['risk_ratio']:.3f} "
            f"with a two-way bootstrap 95% CI of "
            f"[{row['risk_ratio_ci_low']:.3f}, {row['risk_ratio_ci_high']:.3f}]."
        )
        lines.append(
            f"Tail recall is {row['tail_recall']:.3f} and tail precision is "
            f"{row['tail_precision']:.3f}."
        )
    lines.extend(
        [
            "",
            "The tables and figures provide the full rank-wise, threshold-wise, control, and "
            "sensitivity results.",
            "",
        ]
    )
    atomic_text(path, "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--alpha", type=float, default=PRIMARY_ALPHA)
    parser.add_argument("--tau", type=float, default=PRIMARY_TAU)
    parser.add_argument(
        "--mask-definition", choices=("absolute", "same_sign"), default="absolute"
    )
    parser.add_argument("--sensitivity-alphas", default="0.90,0.95,0.975")
    parser.add_argument("--sensitivity-taus", default="0.05,0.10,0.20")
    parser.add_argument("--class-bootstrap", type=int, default=2000)
    parser.add_argument("--two-way-bootstrap", type=int, default=500)
    parser.add_argument("--permutations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260828)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_root = args.results_root.resolve()
    tables = results_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    payloads = load_all(results_root, args.alpha, args.tau, args.mask_definition)
    rng = np.random.default_rng(args.seed)
    print(
        f"[load] classes={len(payloads)} samples_per_class={payloads[0].seeds.size}",
        flush=True,
    )

    direction_metrics, tail_per_class = per_class_metrics(payloads)
    direction_metrics.to_csv(tables / "per_class_direction_metrics.csv", index=False)
    tail_per_class.to_csv(tables / "per_class_tail_metrics.csv", index=False)
    direction_summary = class_bootstrap_summary(
        direction_metrics,
        ("direction_set", "rank"),
        (
            "spearman_abs_coverage",
            "auc_abs_event",
            "logit_beta_z",
            "logit_beta_z2",
        ),
        args.class_bootstrap,
        rng,
    )
    direction_summary.to_csv(tables / "direction_summary.csv", index=False)

    signed_top_per_class = bin_rows(
        payloads, "top", payloads[0].top_ranks, "z_top"
    )
    signed_top_per_class.to_csv(tables / "signed_bins_per_class.csv", index=False)
    signed_macro = class_bootstrap_summary(
        signed_top_per_class,
        ("direction_set", "rank", "bin_index"),
        ("mean_z", "mean_coverage", "event_rate"),
        args.class_bootstrap,
        rng,
    )
    signed_macro.to_csv(tables / "signed_bins_class_macro.csv", index=False)

    curve_summary, tail_summary, combined_summary = two_way_bootstrap(
        payloads, args.two_way_bootstrap, args.seed + 1
    )
    curve_summary.to_csv(tables / "signed_bins_two_way.csv", index=False)
    tail_summary.to_csv(tables / "top5_tail_summary.csv", index=False)
    combined_summary.to_csv(tables / "combined_tail_summary.csv", index=False)

    combined_per_class, combined_bins = combined_bin_rows(payloads)
    combined_per_class.to_csv(tables / "combined_bins_per_class.csv", index=False)
    combined_bins.to_csv(tables / "combined_bins_summary.csv", index=False)

    permutation = permutation_control(payloads, args.permutations, args.seed + 2)
    permutation.to_csv(tables / "seed_permutation_control.csv", index=False)
    permutation_summary = class_bootstrap_summary(
        permutation,
        ("rank",),
        (
            "observed_spearman",
            "permuted_spearman_mean",
            "observed_risk_ratio_t2",
            "permuted_risk_ratio_t2_mean",
        ),
        args.class_bootstrap,
        rng,
    )
    permutation_summary.to_csv(tables / "seed_permutation_summary.csv", index=False)

    sensitivity_alphas = tuple(
        float(value.strip()) for value in args.sensitivity_alphas.split(",") if value.strip()
    )
    sensitivity_taus = tuple(
        float(value.strip()) for value in args.sensitivity_taus.split(",") if value.strip()
    )
    sensitivity = sensitivity_summary(
        results_root, sensitivity_alphas, sensitivity_taus
    )
    sensitivity.to_csv(tables / "definition_sensitivity.csv", index=False)

    analysis_config = {
        "alpha": args.alpha,
        "tau": args.tau,
        "mask_definition": args.mask_definition,
        "sensitivity_alphas": sensitivity_alphas,
        "sensitivity_taus": sensitivity_taus,
        "class_bootstrap": args.class_bootstrap,
        "two_way_bootstrap": args.two_way_bootstrap,
        "permutations": args.permutations,
        "seed": args.seed,
        "n_classes": len(payloads),
        "samples_per_class": int(payloads[0].seeds.size),
        "class_ids": [payload.class_idx for payload in payloads],
        "tail_thresholds": TAIL_THRESHOLDS,
        "center_threshold": CENTER_THRESHOLD,
        "signed_edges": SIGNED_EDGES.tolist(),
    }
    atomic_json(results_root / "analysis_config.json", analysis_config)
    write_summary(
        results_root / "summary.md",
        payloads,
        direction_summary,
        tail_summary,
        combined_summary,
        args.alpha,
        args.tau,
    )
    print(f"[done] tables={tables}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
