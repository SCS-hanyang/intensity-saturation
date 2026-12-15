from __future__ import annotations

from typing import Any

import numpy as np


EPS = np.finfo(np.float64).tiny
T_CRIT_95_DF99 = 1.9842169515086827


def moments_from_blocks(
    counts: np.ndarray, sums: np.ndarray, sums_sq: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(counts, dtype=np.float64)
    sums = np.asarray(sums, dtype=np.float64)
    sums_sq = np.asarray(sums_sq, dtype=np.float64)
    n = counts.sum()
    if n <= 1:
        raise ValueError("at least two samples are required")
    total = sums.sum(axis=0)
    total_sq = sums_sq.sum(axis=0)
    mean = total / n
    variance = (total_sq - np.square(total) / n) / (n - 1.0)
    return mean, np.maximum(variance, EPS)


def leave_one_block_out_moments(
    counts: np.ndarray, sums: np.ndarray, sums_sq: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(counts, dtype=np.float64)
    sums = np.asarray(sums, dtype=np.float64)
    sums_sq = np.asarray(sums_sq, dtype=np.float64)
    total_n = counts.sum()
    total = sums.sum(axis=0)
    total_sq = sums_sq.sum(axis=0)
    n = total_n - counts
    if np.any(n <= 1):
        raise ValueError("leave-one-block-out sample count must exceed one")
    remaining_sum = total[None, :] - sums
    remaining_sq = total_sq[None, :] - sums_sq
    mean = remaining_sum / n[:, None]
    variance = (
        remaining_sq - np.square(remaining_sum) / n[:, None]
    ) / (n[:, None] - 1.0)
    return mean, np.maximum(variance, EPS)


def distribution_effects(
    baseline_mean: np.ndarray,
    baseline_variance: np.ndarray,
    guided_mean: np.ndarray,
    guided_variance: np.ndarray,
) -> dict[str, np.ndarray]:
    baseline_mean = np.asarray(baseline_mean, dtype=np.float64)
    baseline_variance = np.maximum(
        np.asarray(baseline_variance, dtype=np.float64), EPS
    )
    guided_mean = np.asarray(guided_mean, dtype=np.float64)
    guided_variance = np.maximum(
        np.asarray(guided_variance, dtype=np.float64), EPS
    )
    mean_shift = guided_mean - baseline_mean
    mean_shift_standardized = mean_shift / np.sqrt(baseline_variance)
    variance_ratio = guided_variance / baseline_variance
    log_variance_ratio = np.log(variance_ratio)
    std_ratio = np.sqrt(variance_ratio)
    empirical_std_change = std_ratio - 1.0
    mean_kl = 0.5 * np.square(mean_shift_standardized)
    variance_kl = 0.5 * np.maximum(
        np.expm1(log_variance_ratio) - log_variance_ratio, 0.0
    )
    kl_forward = mean_kl + variance_kl
    reverse_kl = 0.5 * (
        log_variance_ratio
        + (baseline_variance + np.square(mean_shift)) / guided_variance
        - 1.0
    )
    kl_symmetric = np.maximum(0.5 * (kl_forward + reverse_kl), 0.0)
    wasserstein_normalized = np.sqrt(
        np.square(mean_shift_standardized) + np.square(std_ratio - 1.0)
    )
    return {
        "mean_shift_raw": mean_shift,
        "mean_shift_standardized": mean_shift_standardized,
        "variance_ratio": variance_ratio,
        "log_variance_ratio": log_variance_ratio,
        "empirical_std_change": empirical_std_change,
        "kl_mean": mean_kl,
        "kl_variance": variance_kl,
        "kl_forward": kl_forward,
        "kl_symmetric": kl_symmetric,
        "wasserstein_normalized": wasserstein_normalized,
    }


def jackknife_se(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim < 2 or values.shape[0] < 2:
        raise ValueError("jackknife values must have shape (blocks, ...)")
    center = values.mean(axis=0)
    return np.sqrt(
        (values.shape[0] - 1.0)
        / values.shape[0]
        * np.square(values - center).sum(axis=0)
    )


def safe_z(effect: np.ndarray, se: np.ndarray) -> np.ndarray:
    effect = np.asarray(effect, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    result = np.zeros_like(effect)
    positive = se > 0
    result[positive] = effect[positive] / se[positive]
    result[~positive & (effect > 0)] = np.inf
    result[~positive & (effect < 0)] = -np.inf
    return result


def effect_statistics_from_blocks(
    baseline_counts: np.ndarray,
    baseline_sum: np.ndarray,
    baseline_sumsq: np.ndarray,
    guided_counts: np.ndarray,
    guided_sum: np.ndarray,
    guided_sumsq: np.ndarray,
) -> dict[str, np.ndarray]:
    baseline_counts = np.asarray(baseline_counts, dtype=np.float64)
    guided_counts = np.asarray(guided_counts, dtype=np.float64)
    if baseline_counts.shape != guided_counts.shape:
        raise ValueError("paired block-count shapes differ")
    if not np.array_equal(baseline_counts, guided_counts):
        raise ValueError("paired baseline/guided block counts differ")

    baseline_mean, baseline_variance = moments_from_blocks(
        baseline_counts, baseline_sum, baseline_sumsq
    )
    guided_mean, guided_variance = moments_from_blocks(
        guided_counts, guided_sum, guided_sumsq
    )
    point = distribution_effects(
        baseline_mean, baseline_variance, guided_mean, guided_variance
    )

    baseline_mean_loo, baseline_variance_loo = leave_one_block_out_moments(
        baseline_counts, baseline_sum, baseline_sumsq
    )
    guided_mean_loo, guided_variance_loo = leave_one_block_out_moments(
        guided_counts, guided_sum, guided_sumsq
    )
    loo = distribution_effects(
        baseline_mean_loo,
        baseline_variance_loo,
        guided_mean_loo,
        guided_variance_loo,
    )

    output: dict[str, np.ndarray] = {
        "baseline_mean": baseline_mean,
        "baseline_variance": baseline_variance,
        "guided_mean": guided_mean,
        "guided_variance": guided_variance,
        **point,
    }
    for name in (
        "mean_shift_standardized",
        "log_variance_ratio",
        "kl_forward",
        "kl_symmetric",
        "wasserstein_normalized",
    ):
        output[f"{name}_se"] = jackknife_se(loo[name])

    block_count = baseline_counts.size
    symmetric_loo_mean = loo["kl_symmetric"].mean(axis=0)
    output["kl_symmetric_bias_corrected"] = np.maximum(
        block_count * point["kl_symmetric"]
        - (block_count - 1.0) * symmetric_loo_mean,
        0.0,
    )

    mean_se = output["mean_shift_standardized_se"]
    log_variance_se = output["log_variance_ratio_se"]
    symmetric_kl_se = output["kl_symmetric_se"]
    output["mean_shift_standardized_ci_low"] = (
        point["mean_shift_standardized"] - T_CRIT_95_DF99 * mean_se
    )
    output["mean_shift_standardized_ci_high"] = (
        point["mean_shift_standardized"] + T_CRIT_95_DF99 * mean_se
    )
    output["log_variance_ratio_ci_low"] = (
        point["log_variance_ratio"] - T_CRIT_95_DF99 * log_variance_se
    )
    output["log_variance_ratio_ci_high"] = (
        point["log_variance_ratio"] + T_CRIT_95_DF99 * log_variance_se
    )
    output["empirical_std_change_ci_low"] = np.expm1(
        0.5 * output["log_variance_ratio_ci_low"]
    )
    output["empirical_std_change_ci_high"] = np.expm1(
        0.5 * output["log_variance_ratio_ci_high"]
    )
    output["kl_symmetric_ci_low"] = np.maximum(
        output["kl_symmetric_bias_corrected"]
        - T_CRIT_95_DF99 * symmetric_kl_se,
        0.0,
    )
    output["kl_symmetric_ci_high"] = (
        output["kl_symmetric_bias_corrected"]
        + T_CRIT_95_DF99 * symmetric_kl_se
    )
    output["mean_shift_z"] = safe_z(
        point["mean_shift_standardized"], mean_se
    )
    output["variance_z"] = safe_z(
        point["log_variance_ratio"], log_variance_se
    )
    output["kl_symmetric_z"] = safe_z(
        output["kl_symmetric_bias_corrected"], symmetric_kl_se
    )
    output["variance_resolved"] = (
        (output["log_variance_ratio_ci_low"] > 0.0)
        | (output["log_variance_ratio_ci_high"] < 0.0)
    )
    output["mean_resolved"] = (
        (output["mean_shift_standardized_ci_low"] > 0.0)
        | (output["mean_shift_standardized_ci_high"] < 0.0)
    )
    return output


def finite_summary(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {
        "n": int(values.size),
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }
