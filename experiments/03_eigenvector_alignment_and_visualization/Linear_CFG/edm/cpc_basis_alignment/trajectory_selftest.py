#!/usr/bin/env python3
"""Synthetic regression tests for direct CPC-trajectory validation."""

from __future__ import annotations

import math

import numpy as np
import torch

from trajectory_metrics import (
    cpc_homogeneous_gain,
    full_heun_adjoint_rows,
    full_heun_particular,
    integrate_continuous_mean_shift,
    prepare_resolvent,
    scalar_cpc_heun,
)


def random_orthogonal(d: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=generator, dtype=torch.float64))
    return q


def main() -> None:
    torch.set_default_dtype(torch.float64)
    d, k = 18, 6
    q = random_orthogonal(d, 3)
    sc = torch.linspace(45.0, 0.5, d)
    su = torch.linspace(31.0, 0.2, d)
    delta = torch.linspace(-1.2, 0.9, d)
    gamma = 3.0
    sigmas = np.array([80.0, 55.0, 31.0, 17.0, 8.28158222], dtype=np.float64)
    checkpoints = [1, 2, 3, 4]

    c_res = prepare_resolvent(q, sc, sigmas[-1], energy_target=1.0, max_rank=d)
    u_res = prepare_resolvent(q, su, sigmas[-1], energy_target=1.0, max_rank=d)
    delta_modes = (q.T @ delta).numpy()
    diagonal_gain, diagonal_shift = scalar_cpc_heun(
        sigmas, checkpoints, sc.numpy(), su.numpy(), gamma, delta_modes
    )
    adjoint = full_heun_adjoint_rows(
        sigmas, checkpoints, q[:, :k], gamma, c_res, u_res
    )
    particular = full_heun_particular(
        sigmas, checkpoints, gamma, delta, c_res, u_res
    )
    for row, checkpoint in enumerate(checkpoints):
        expected_rows = q[:, :k] * torch.as_tensor(diagonal_gain[row, :k]).unsqueeze(0)
        assert torch.allclose(adjoint[checkpoint], expected_rows, atol=2e-11, rtol=2e-11)
        expected_shift = torch.as_tensor(diagonal_shift[row, :k])
        measured_shift = q[:, :k].T @ particular[checkpoint]
        assert torch.allclose(measured_shift, expected_shift, atol=2e-11, rtol=2e-11)

    # The continuous formula must agree with a very fine-grid integration.
    fine = np.geomspace(80.0, 8.28158222, 50001)
    fine_gain, fine_shift = scalar_cpc_heun(
        fine, [fine.size - 1], sc.numpy(), su.numpy(), gamma, delta_modes
    )
    analytic_gain = cpc_homogeneous_gain(
        np.array([fine[-1]]), sc.numpy(), su.numpy(), gamma
    )
    analytic_shift = integrate_continuous_mean_shift(
        sc.numpy(), su.numpy(), gamma, delta_modes, [fine[-1]], n_substeps=50000
    )
    assert np.max(np.abs(fine_gain - analytic_gain)) < 2e-8
    assert np.max(np.abs(fine_shift - analytic_shift)) < 2e-8

    # A rotation across unequal eigenvalues breaks exact CPC agreement.
    angle = math.radians(29.0)
    rotation = torch.eye(d)
    rotation[:2, :2] = torch.tensor(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    qr = q @ rotation
    u_rotated = prepare_resolvent(qr, su, sigmas[-1], energy_target=1.0, max_rank=d)
    rotated = full_heun_adjoint_rows(
        sigmas, [4], q[:, :k], gamma, c_res, u_rotated
    )[4]
    diagonal_prediction = q[:, :k] * torch.as_tensor(diagonal_gain[-1, :k]).unsqueeze(0)
    assert torch.linalg.vector_norm(rotated - diagonal_prediction) > 1e-5

    print("CPC trajectory self-test passed")


if __name__ == "__main__":
    main()
