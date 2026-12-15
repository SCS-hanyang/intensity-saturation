#!/usr/bin/env python3
"""Deterministic tests for RIS-mask prediction helpers."""

from __future__ import annotations

import numpy as np
import torch

try:
    from .ris_overlap_common import (
        METHOD_IDS,
        PREDICTOR_SPECS,
        binary_accuracy_from_counts,
        build_sigma_schedule,
        crossfit_affine_by_mode,
        expected_bernoulli_accuracy,
        linear_heun_gain,
        probability_ode_gain,
        ris_mask,
    )
except ImportError:
    from ris_overlap_common import (
        METHOD_IDS,
        PREDICTOR_SPECS,
        binary_accuracy_from_counts,
        build_sigma_schedule,
        crossfit_affine_by_mode,
        expected_bernoulli_accuracy,
        linear_heun_gain,
        probability_ode_gain,
        ris_mask,
    )


def test_method_grid() -> None:
    assert len(METHOD_IDS) == 26
    assert len(set(METHOD_IDS)) == len(METHOD_IDS)
    assert sum(spec["family"] == "full" for spec in PREDICTOR_SPECS) == 2
    assert sum(str(spec["family"]).startswith("gaussian_top") for spec in PREDICTOR_SPECS) == 12
    assert sum(str(spec["family"]).startswith("regression_top") for spec in PREDICTOR_SPECS) == 12


def test_absolute_rgb_mask() -> None:
    images = torch.zeros((4, 3, 64, 64), dtype=torch.float32)
    images[0, :, 0, 0] = torch.tensor([0.96, -0.97, 0.98])
    images[1, :, 0, 0] = torch.tensor([0.96, 0.94, 0.98])
    images[2, :, 0, 0] = -0.96
    images[3, :, 0, 0] = 0.95
    count = ris_mask(images.reshape(4, -1), 0.95).sum((-2, -1))
    np.testing.assert_array_equal(count.numpy(), np.asarray([1, 0, 1, 0]))


def test_gains() -> None:
    eigenvalues = torch.tensor([0.25, 1.0, 9.0], dtype=torch.float64)
    ode = probability_ode_gain(eigenvalues, 4.0)
    torch.testing.assert_close(ode, torch.sqrt(eigenvalues / (eigenvalues + 16.0)))
    schedule = build_sigma_schedule(7, 0.002, 4.0, 3.0)
    gain = linear_heun_gain(eigenvalues, schedule)
    state = torch.ones_like(eigenvalues)
    for index, (sigma_cur, sigma_next) in enumerate(zip(schedule[:-1], schedule[1:])):
        shrink_cur = eigenvalues / (eigenvalues + sigma_cur.square())
        derivative_cur = state * (1.0 - shrink_cur) / sigma_cur
        proposal = state + (sigma_next - sigma_cur) * derivative_cur
        if index < len(schedule) - 2:
            shrink_next = eigenvalues / (eigenvalues + sigma_next.square())
            derivative_next = proposal * (1.0 - shrink_next) / sigma_next
            state = state + (sigma_next - sigma_cur) * 0.5 * (
                derivative_cur + derivative_next
            )
        else:
            state = proposal
    torch.testing.assert_close(gain, state)


def test_crossfit_affine() -> None:
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(100, 5))
    slopes = np.asarray([0.2, -0.5, 1.1, 2.0, 0.0])
    intercepts = np.asarray([1.0, 0.3, -0.2, 0.0, 4.0])
    y = x * slopes + intercepts
    predicted, coefficients = crossfit_affine_by_mode(x, y, n_folds=5)
    np.testing.assert_allclose(predicted, y, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        coefficients[:, :, 0], np.broadcast_to(slopes, (5, 5)), atol=1e-12
    )
    np.testing.assert_allclose(
        coefficients[:, :, 1], np.broadcast_to(intercepts, (5, 5)), atol=1e-12
    )


def test_binary_accuracy() -> None:
    # Four pixels: actual={0, 1}, predicted={1, 2}; TP=1, TN=1.
    assert binary_accuracy_from_counts(1, 3, 4) == 0.5
    assert expected_bernoulli_accuracy(
        1, 4, negative_probability=1.0
    ) == 0.75
    assert expected_bernoulli_accuracy(
        1, 4, negative_probability=0.0
    ) == 0.25
    assert np.isclose(
        expected_bernoulli_accuracy(1, 4, negative_probability=0.95), 0.725
    )
    try:
        expected_bernoulli_accuracy(1, 4, negative_probability=1.01)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid Bernoulli probability was accepted")


def main() -> int:
    test_method_grid()
    test_absolute_rgb_mask()
    test_gains()
    test_crossfit_affine()
    test_binary_accuracy()
    print("RIS-mask prediction selftest passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
