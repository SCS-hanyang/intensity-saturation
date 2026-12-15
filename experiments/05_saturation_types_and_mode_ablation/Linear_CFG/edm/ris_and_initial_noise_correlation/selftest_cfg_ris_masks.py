#!/usr/bin/env python3
"""Synthetic checks for CFG RIS-mask prediction math and schemas."""

from __future__ import annotations

import numpy as np
import torch

try:
    from .cfg_ris_overlap_common import (
        COMMON_WEIGHTS,
        DENSE_47_ONLY_WEIGHTS,
        LEGACY_10_ONLY_WEIGHTS,
        METHOD_IDS,
        PREDICTOR_SPECS,
        weight_scope,
    )
    from .predict_cfg_ris_masks import (
        analytic_cfg_affines,
        exact_linear_cfg_heun_batch,
        heun_cfg_affines,
    )
    from .ris_overlap_common import (
        build_sigma_schedule,
        linear_heun_gain,
        probability_ode_gain,
    )
except ImportError:
    from cfg_ris_overlap_common import (
        COMMON_WEIGHTS,
        DENSE_47_ONLY_WEIGHTS,
        LEGACY_10_ONLY_WEIGHTS,
        METHOD_IDS,
        PREDICTOR_SPECS,
        weight_scope,
    )
    from predict_cfg_ris_masks import (
        analytic_cfg_affines,
        exact_linear_cfg_heun_batch,
        heun_cfg_affines,
    )
    from ris_overlap_common import (
        build_sigma_schedule,
        linear_heun_gain,
        probability_ode_gain,
    )


def check_schema() -> None:
    assert len(METHOD_IDS) == 11
    assert len(set(METHOD_IDS)) == len(METHOD_IDS)
    assert len(PREDICTOR_SPECS) == len(METHOD_IDS)
    assert COMMON_WEIGHTS == (1.0, 3.0, 5.0, 10.0)
    assert DENSE_47_ONLY_WEIGHTS == (2.0, 2.5, 3.5, 8.0)
    assert LEGACY_10_ONLY_WEIGHTS == (0.0, 7.0, 9.0, 15.0)
    assert weight_scope(3.0)["scope_id"] == "common_57"
    assert weight_scope(2.5)["scope_id"] == "dense_47"
    assert weight_scope(15.0)["scope_id"] == "legacy_10"


def check_zero_guidance() -> None:
    lambda_c = np.asarray([0.001, 0.2, 3.0, 500.0], dtype=np.float64)
    lambda_uc = np.asarray([0.002, 0.1, 5.0, 700.0], dtype=np.float64)
    sigma_max = 80.0
    analytic_gain, analytic_shift = analytic_cfg_affines(
        lambda_c, lambda_uc, [0.0], sigma_max, integration_steps=512
    )
    expected_analytic = probability_ode_gain(
        torch.from_numpy(lambda_c), sigma_max
    ).numpy()
    assert np.allclose(analytic_gain[0], expected_analytic, rtol=1e-12, atol=1e-12)
    assert np.array_equal(analytic_shift[0], np.zeros_like(lambda_c))

    schedule = build_sigma_schedule(32, 0.002, sigma_max, 7.0)
    heun_gain, heun_shift = heun_cfg_affines(
        lambda_c, lambda_uc, [0.0], schedule.numpy()
    )
    expected_heun = linear_heun_gain(torch.from_numpy(lambda_c), schedule).numpy()
    assert np.allclose(heun_gain[0], expected_heun, rtol=1e-12, atol=1e-12)
    assert np.array_equal(heun_shift[0], np.zeros_like(lambda_c))


def check_isotropic_closed_form() -> None:
    """Equal covariances have gain independent of gamma and a simple mean shift."""
    eigenvalue = 2.5
    sigma_max = 80.0
    gamma = np.asarray([-1.0, 1.0, 4.0, 14.0])
    analytic_gain, analytic_shift = analytic_cfg_affines(
        np.asarray([eigenvalue]),
        np.asarray([eigenvalue]),
        gamma,
        sigma_max,
        integration_steps=2048,
    )
    base_gain = np.sqrt(eigenvalue / (eigenvalue + sigma_max**2))
    expected_shift = gamma * (1.0 - base_gain)
    assert np.allclose(analytic_gain[:, 0], base_gain, rtol=1e-12, atol=1e-12)
    assert np.allclose(analytic_shift[:, 0], expected_shift, rtol=2e-8, atol=2e-8)


def check_nonisotropic_integral() -> None:
    from scipy.integrate import quad

    sigma_max = 80.0
    cases = ((1.0, 2.0, -1.0), (5.0, 10.0, 1.0), (2.0, 1.0, 4.0))
    for lambda_c, lambda_uc, gamma in cases:
        _, shift = analytic_cfg_affines(
            np.asarray([lambda_c]),
            np.asarray([lambda_uc]),
            [gamma],
            sigma_max,
            integration_steps=2048,
        )
        exponent = gamma / 2.0 - 1.0
        integral = quad(
            lambda value: (lambda_uc + value) ** exponent
            / (lambda_c + value) ** ((gamma + 1.0) / 2.0),
            0.0,
            sigma_max**2,
            epsabs=1e-11,
            epsrel=1e-11,
            limit=400,
        )[0]
        b_zero = (
            np.sqrt(lambda_c)
            * (lambda_c / lambda_uc) ** (gamma / 2.0)
            * 0.5
            * integral
        )
        expected_shift = gamma * b_zero
        assert np.isclose(shift[0, 0], expected_shift, rtol=2e-7, atol=2e-8)


def check_exact_heun_matches_cpc_when_bases_are_shared() -> None:
    generator = torch.Generator().manual_seed(123)
    raw = torch.randn((4, 4), generator=generator, dtype=torch.float64)
    basis, _ = torch.linalg.qr(raw)
    lambda_c = torch.tensor([5.0, 2.0, 0.5, 0.1], dtype=torch.float64)
    lambda_uc = torch.tensor([3.0, 4.0, 0.2, 0.3], dtype=torch.float64)
    mean_c = torch.tensor([0.2, -0.1, 0.3, 0.0], dtype=torch.float64)
    mean_uc = torch.tensor([-0.2, 0.4, 0.1, -0.1], dtype=torch.float64)
    weights = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64)
    noise = torch.randn((3, 4), generator=generator, dtype=torch.float64)
    schedule = build_sigma_schedule(16, 0.002, 80.0, 7.0)
    exact = exact_linear_cfg_heun_batch(
        noise,
        weights,
        schedule,
        (mean_c, basis, lambda_c),
        (mean_uc, basis, lambda_uc),
    )
    gain, shift = heun_cfg_affines(
        lambda_c.numpy(), lambda_uc.numpy(), weights.numpy() - 1.0, schedule.numpy()
    )
    initial_coefficients = (noise * schedule[0] - mean_c) @ basis
    delta = basis.T @ (mean_c - mean_uc)
    expected_coefficients = (
        initial_coefficients.unsqueeze(0) * torch.from_numpy(gain).unsqueeze(1)
        + torch.from_numpy(shift).unsqueeze(1) * delta[None, None, :]
    )
    expected = mean_c[None, None, :] + expected_coefficients @ basis.T
    assert torch.allclose(exact, expected, rtol=2e-11, atol=2e-11)


def main() -> int:
    check_schema()
    check_zero_guidance()
    check_isotropic_closed_form()
    check_nonisotropic_integral()
    check_exact_heun_matches_cpc_when_bases_are_shared()
    print("CFG RIS-mask self-test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
