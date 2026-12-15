#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from effect_common import distribution_effects, effect_statistics_from_blocks


def block_moments(values: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_blocks = values.shape[0] // block_size
    values = values[: n_blocks * block_size]
    blocks = values.reshape(n_blocks, block_size, values.shape[1])
    counts = np.full(n_blocks, block_size, dtype=np.int32)
    return counts, blocks.sum(axis=1), np.square(blocks).sum(axis=1)


def assert_close(name: str, actual: np.ndarray, expected: np.ndarray, tolerance: float) -> None:
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    if error > tolerance:
        raise AssertionError(f"{name}: max error {error} exceeds {tolerance}")


def main() -> None:
    rng = np.random.default_rng(20260825)
    n, dimension, block_size = 20000, 6, 100
    baseline = rng.normal(size=(n, dimension)) * np.linspace(0.5, 2.0, dimension)
    paired_noise = rng.normal(size=(n, dimension))
    guided = 0.75 * baseline + np.sqrt(1.0 - 0.75**2) * paired_noise
    guided = guided * 1.2 + 0.3
    base_counts, base_sum, base_sumsq = block_moments(baseline, block_size)
    guided_counts, guided_sum, guided_sumsq = block_moments(guided, block_size)
    statistics = effect_statistics_from_blocks(
        base_counts,
        base_sum,
        base_sumsq,
        guided_counts,
        guided_sum,
        guided_sumsq,
    )
    direct = distribution_effects(
        baseline.mean(axis=0),
        baseline.var(axis=0, ddof=1),
        guided.mean(axis=0),
        guided.var(axis=0, ddof=1),
    )
    for name in (
        "mean_shift_standardized",
        "log_variance_ratio",
        "empirical_std_change",
        "kl_mean",
        "kl_variance",
        "kl_forward",
        "kl_symmetric",
        "wasserstein_normalized",
    ):
        assert_close(name, statistics[name], direct[name], 1e-10)
    if not np.all(np.isfinite(statistics["variance_z"])):
        raise AssertionError("variance z contains non-finite values")
    if not np.all(statistics["kl_forward"] >= 0):
        raise AssertionError("forward KL must be nonnegative")
    if not np.all(statistics["kl_symmetric"] >= 0):
        raise AssertionError("symmetric KL must be nonnegative")
    if statistics["variance_resolved"].mean() < 0.8:
        raise AssertionError("known scale change should be resolved")

    identical = effect_statistics_from_blocks(
        base_counts,
        base_sum,
        base_sumsq,
        base_counts,
        base_sum,
        base_sumsq,
    )
    assert_close(
        "identical mean shift", identical["mean_shift_standardized"], np.zeros(dimension), 1e-12
    )
    assert_close(
        "identical log variance", identical["log_variance_ratio"], np.zeros(dimension), 1e-12
    )
    assert_close(
        "identical KL", identical["kl_symmetric"], np.zeros(dimension), 1e-12
    )
    print("effect-size self-test passed")


if __name__ == "__main__":
    main()
