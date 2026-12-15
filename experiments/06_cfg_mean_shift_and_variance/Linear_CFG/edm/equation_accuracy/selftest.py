#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from aggregate import bootstrap_top10_ci, direction_metrics, magnitude_metrics, mean_metrics
from common import log_h


def test_metrics() -> None:
    pred = np.array([True, True, False, False])
    actual = np.array([True, False, False, False])
    dm = direction_metrics(pred, actual)
    assert abs(dm["direction_accuracy"] - 0.75) < 1e-12
    assert abs(dm["h_gt1_agreement"] - 0.5) < 1e-12
    assert abs(dm["h_lt1_agreement"] - 1.0) < 1e-12

    x = np.linspace(-0.7, 0.8, 20)
    mm = magnitude_metrics(x, x)
    assert abs(mm["theory_r2_zero"] - 1.0) < 1e-12
    assert abs(mm["calibration_slope"] - 1.0) < 1e-12
    assert abs(mm["median_multiplicative_error"] - 1.0) < 1e-12

    delta = np.array([-3.0, -1.0, 0.5, 2.0])
    mean = mean_metrics(delta, 4.0 * delta)
    assert abs(mean["signed_cosine"] - 1.0) < 1e-12
    assert abs(mean["profile_cosine"] - 1.0) < 1e-12
    assert abs(mean["energy_weighted_sign_agreement"] - 1.0) < 1e-12


def test_h() -> None:
    lc = np.array([8.0, 2.0])
    lu = np.array([2.0, 8.0])
    values = np.exp(log_h(lc, lu, 0.0))
    assert values[0] > 1.0
    assert values[1] < 1.0


def test_block_bootstrap() -> None:
    rng = np.random.default_rng(7)
    blocks, block_size, top = 20, 100, 10
    base = rng.normal(size=(blocks, block_size, top))
    guided = 1.5 * base + rng.normal(scale=0.02, size=base.shape)
    record: dict[str, np.ndarray] = {
        "block_counts": np.zeros((1, 2, blocks), dtype=np.int32),
        "block_sum": np.zeros((1, 2, blocks, top), dtype=np.float64),
        "block_sumsq": np.zeros((1, 2, blocks, top), dtype=np.float64),
    }
    for slot, values in enumerate((base, guided)):
        record["block_counts"][0, slot] = block_size
        record["block_sum"][0, slot] = values.sum(axis=1)
        record["block_sumsq"][0, slot] = np.square(values).sum(axis=1)
    low, high = bootstrap_top10_ci(record, 0, 1, 0, 500, np.random.default_rng(8))
    assert np.all(low > 2.0)
    assert np.all(high < 2.5)


def main() -> None:
    test_metrics()
    test_h()
    test_block_bootstrap()
    print("equation_accuracy self-test passed")


if __name__ == "__main__":
    main()

