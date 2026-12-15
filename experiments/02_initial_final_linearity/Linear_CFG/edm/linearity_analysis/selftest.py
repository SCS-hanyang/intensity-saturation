#!/usr/bin/env python3
"""CPU-only numerical tests for the linearity analysis pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from common import (
    analyze_projected_trajectory,
    build_sigma_schedule,
    leave_one_out_mean,
    metric_bundle,
    save_npz,
    scalar_heun_trajectory,
)


def check_schedule() -> None:
    sigmas = build_sigma_schedule()
    assert sigmas.shape == (33,)
    assert np.all(np.diff(sigmas) < 0)
    assert sigmas[0] == 80.0
    assert sigmas[-1] == 0.0
    assert abs(sigmas[11] - 8.281582220194846) < 1e-12


def check_leave_one_out() -> None:
    rng = np.random.default_rng(10)
    values = rng.normal(size=(17, 5, 3))
    observed = leave_one_out_mean(values)
    expected = np.stack(
        [np.delete(values, index, axis=0).mean(axis=0) for index in range(values.shape[0])],
        axis=0,
    )
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-14)
    full = values.mean(axis=0, keepdims=True)
    np.testing.assert_allclose(
        full - observed,
        (values - full) / (values.shape[0] - 1),
        rtol=0,
        atol=1e-14,
    )


def check_fixed_heun_and_metrics() -> None:
    rng = np.random.default_rng(20)
    sigmas = build_sigma_schedule(num_steps=6)
    lam = np.asarray([700.0, 120.0, 10.0])
    initial = rng.normal(size=(64, 3)) * 80.0
    fixed = scalar_heun_trajectory(initial, sigmas, lam)
    zero_state = np.zeros((sigmas.size, lam.size), dtype=np.float64)
    zero_euler = np.zeros((sigmas.size - 2, lam.size), dtype=np.float64)
    dynamic_zero = scalar_heun_trajectory(
        initial, sigmas, lam, mean_state=zero_state, mean_euler=zero_euler
    )
    for key in fixed:
        np.testing.assert_allclose(fixed[key], dynamic_zero[key], rtol=0, atol=1e-13)

    fixed_metrics, dynamic_metrics, _fixed_raw, _dynamic_raw = analyze_projected_trajectory(
        fixed["state_coeff"],
        fixed["denoised_coeff"],
        fixed["euler_state_coeff"],
        fixed["corrector_denoised_coeff"],
        sigmas,
        lam,
    )
    assert float(np.nanmax(np.abs(fixed_metrics["local_predictor.nrmse"]))) < 1e-13
    assert float(np.nanmax(np.abs(fixed_metrics["local_corrector.nrmse"]))) < 1e-13
    assert float(np.nanmax(np.abs(fixed_metrics["free_trajectory.nrmse"]))) < 1e-13

    fixed_r2 = fixed_metrics["local_predictor.pearson_r2"]
    dynamic_r2 = dynamic_metrics["local_predictor.full.pearson_r2"]
    np.testing.assert_allclose(fixed_r2, dynamic_r2, rtol=0, atol=1e-12)


def check_constant_shift_invariance() -> None:
    rng = np.random.default_rng(30)
    actual = rng.normal(size=(128, 7, 4))
    predicted = 0.8 * actual + rng.normal(scale=0.2, size=actual.shape)
    shift = rng.normal(size=(1, 7, 4))
    lam = np.asarray([20.0, 15.0, 10.0, 5.0])
    base = metric_bundle(actual, predicted, lam)
    shifted = metric_bundle(actual, predicted + shift, lam)
    np.testing.assert_allclose(base["pearson_r2"], shifted["pearson_r2"], atol=1e-12)
    np.testing.assert_allclose(
        base["slope_predicted_to_actual"],
        shifted["slope_predicted_to_actual"],
        atol=1e-12,
    )


def check_atomic_npz() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "test.npz"
        save_npz(path, value=np.arange(5))
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["value"], np.arange(5))


def main() -> int:
    check_schedule()
    check_leave_one_out()
    check_fixed_heun_and_metrics()
    check_constant_shift_invariance()
    check_atomic_npz()
    print("all linearity_analysis self-tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
