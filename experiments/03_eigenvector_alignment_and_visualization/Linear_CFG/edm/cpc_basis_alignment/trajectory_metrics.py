"""Numerical kernels for direct validation of the analytic CPC trajectory.

The experiment separates three objects:

``analytic``
    The continuous closed-form trajectory under common principal components.
``diagonal_heun``
    The same decoupled CPC ODE integrated on the sampler's 32-step EDM grid.
``full_heun``
    The non-commuting conditional/unconditional Gaussian ODE integrated on the
    identical grid.

The full trajectory is linear-affine.  Instead of Monte-Carlo samples, this
module propagates the exact top-k row operators and the particular mean-shift
solution.  Expected squared errors for ``x_T ~ N(0, sigma_T^2 I)`` are therefore
computed without sampling noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch


EDM_SIGMA_MIN = 0.002
EDM_SIGMA_MAX = 80.0
EDM_RHO = 7.0


def edm_sigma_schedule(
    n_steps: int = 32,
    sigma_min: float = EDM_SIGMA_MIN,
    sigma_max: float = EDM_SIGMA_MAX,
    rho: float = EDM_RHO,
) -> np.ndarray:
    ramp = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)
    return (
        sigma_max ** (1.0 / rho)
        + ramp * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
    ) ** rho


def cpc_h(
    sigma: np.ndarray | float,
    lambda_c: np.ndarray,
    lambda_uc: np.ndarray,
    sigma_t: float = EDM_SIGMA_MAX,
) -> np.ndarray:
    """The mode-wise variance-ratio factor h_i(sigma)."""
    sigma = np.asarray(sigma, dtype=np.float64)
    lc = np.asarray(lambda_c, dtype=np.float64)
    lu = np.asarray(lambda_uc, dtype=np.float64)
    s2 = np.expand_dims(sigma * sigma, axis=-1)
    return ((lc + s2) / (lc + sigma_t**2)) * ((lu + sigma_t**2) / (lu + s2))


def cpc_homogeneous_gain(
    sigma: np.ndarray | float,
    lambda_c: np.ndarray,
    lambda_uc: np.ndarray,
    gamma: float,
    sigma_t: float = EDM_SIGMA_MAX,
) -> np.ndarray:
    """Coefficient multiplying u_c,i^T (x_T - mu_c)."""
    sigma = np.asarray(sigma, dtype=np.float64)
    lc = np.asarray(lambda_c, dtype=np.float64)
    base = np.sqrt((lc + np.expand_dims(sigma * sigma, -1)) / (lc + sigma_t**2))
    return np.power(cpc_h(sigma, lc, lambda_uc, sigma_t), gamma / 2.0) * base


def mode_linear_forcing(
    sigma: float,
    lambda_c: np.ndarray,
    lambda_uc: np.ndarray,
    gamma: float,
    delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return l_i(sigma), f_i(sigma) in dc_i/dsigma=l_i c_i+f_i."""
    s2 = sigma * sigma
    lc = np.asarray(lambda_c, dtype=np.float64)
    lu = np.asarray(lambda_uc, dtype=np.float64)
    linear = sigma / (lc + s2) - gamma * sigma * (lc - lu) / ((lc + s2) * (lu + s2))
    forcing = -gamma * sigma * np.asarray(delta, dtype=np.float64) / (lu + s2)
    return linear, forcing


def integrate_continuous_mean_shift(
    lambda_c: np.ndarray,
    lambda_uc: np.ndarray,
    gamma: float,
    delta: np.ndarray,
    record_sigmas: Iterable[float],
    sigma_t: float = EDM_SIGMA_MAX,
    n_substeps: int = 12000,
) -> np.ndarray:
    """Continuous CPC particular solution M_i(sigma), with M_i(sigma_T)=0."""
    marks = np.asarray(list(record_sigmas), dtype=np.float64)
    if marks.ndim != 1 or marks.size == 0 or not np.all(np.diff(marks) < 0):
        raise ValueError("record_sigmas must be a non-empty, strictly decreasing sequence")
    if marks[0] >= sigma_t or marks[-1] <= 0:
        raise ValueError("record_sigmas must lie strictly between zero and sigma_t")

    grid = np.geomspace(sigma_t, float(marks[-1]), n_substeps + 1)
    grid = np.unique(np.concatenate([grid, marks]))[::-1]
    state = np.zeros_like(np.asarray(lambda_c, dtype=np.float64))
    out = np.empty((marks.size, state.size), dtype=np.float64)
    mark = 0
    for a, b in zip(grid[:-1], grid[1:]):
        h = b - a
        l1, f1 = mode_linear_forcing(a, lambda_c, lambda_uc, gamma, delta)
        d1 = l1 * state + f1
        l2, f2 = mode_linear_forcing(b, lambda_c, lambda_uc, gamma, delta)
        d2 = l2 * (state + h * d1) + f2
        state = state + 0.5 * h * (d1 + d2)
        while mark < marks.size and b <= marks[mark] + 1e-12:
            out[mark] = state
            mark += 1
    if mark != marks.size:
        raise RuntimeError(f"recorded only {mark}/{marks.size} requested sigmas")
    return out


def scalar_cpc_heun(
    sigmas: np.ndarray,
    checkpoint_indices: Iterable[int],
    lambda_c: np.ndarray,
    lambda_uc: np.ndarray,
    gamma: float,
    delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """CPC homogeneous gain and mean shift on the exact discrete EDM grid."""
    sigmas = np.asarray(sigmas, dtype=np.float64)
    checkpoints = list(checkpoint_indices)
    if not checkpoints or checkpoints != sorted(set(checkpoints)):
        raise ValueError("checkpoint_indices must be sorted and unique")
    if checkpoints[0] <= 0 or checkpoints[-1] >= sigmas.size:
        raise ValueError("checkpoint indices must exclude sigma_T and lie within the schedule")

    gain = np.ones_like(np.asarray(lambda_c, dtype=np.float64))
    shift = np.zeros_like(gain)
    gains: list[np.ndarray] = []
    shifts: list[np.ndarray] = []
    checkpoint_set = set(checkpoints)
    for step in range(checkpoints[-1]):
        a, b = float(sigmas[step]), float(sigmas[step + 1])
        h = b - a
        l1, f1 = mode_linear_forcing(a, lambda_c, lambda_uc, gamma, delta)
        l2, f2 = mode_linear_forcing(b, lambda_c, lambda_uc, gamma, delta)
        step_gain = 1.0 + 0.5 * h * (l1 + l2 * (1.0 + h * l1))
        step_shift = 0.5 * h * (f1 + l2 * h * f1 + f2)
        gain = step_gain * gain
        shift = step_gain * shift + step_shift
        if step + 1 in checkpoint_set:
            gains.append(gain.copy())
            shifts.append(shift.copy())
    return np.stack(gains), np.stack(shifts)


@dataclass
class LowRankResolvent:
    """Isotropic resolvent plus a spectrally truncated covariance correction."""

    U: torch.Tensor
    S: torch.Tensor
    rank: int
    correction_energy_capture: float
    tail_relative_frobenius: float
    top_gram_max_abs: float

    def apply(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        s2 = float(sigma) ** 2
        projection = self.U.T @ x
        correction = self.S / (s2 * (self.S + s2))
        if x.ndim == 1:
            return x / s2 - self.U @ (correction * projection)
        return x / s2 - self.U @ (correction.unsqueeze(1) * projection)


def prepare_resolvent(
    U: torch.Tensor,
    S: torch.Tensor,
    sigma_min: float,
    energy_target: float = 0.9999,
    max_rank: int = 2048,
) -> LowRankResolvent:
    """Choose rank by the resolvent-correction Frobenius energy at sigma_min."""
    if not 0 < energy_target <= 1:
        raise ValueError("energy_target must lie in (0,1]")
    spectrum = S.detach().double().clamp_min(0)
    weights = spectrum / (spectrum + float(sigma_min) ** 2)
    energy = weights.square()
    total = energy.sum().clamp_min(torch.finfo(torch.float64).tiny)
    cumulative = torch.cumsum(energy, dim=0) / total
    rank = int(torch.searchsorted(cumulative, energy_target).item()) + 1
    rank = min(rank, max_rank, U.shape[1])
    capture = float(cumulative[rank - 1])
    Ur = U[:, :rank].contiguous()
    norms = torch.linalg.vector_norm(Ur, dim=0).clamp_min(torch.finfo(Ur.dtype).eps)
    Ur = Ur / norms.unsqueeze(0)
    sample = min(rank, 128)
    gram = Ur[:, :sample].T @ Ur[:, :sample]
    eye = torch.eye(sample, device=U.device, dtype=U.dtype)
    return LowRankResolvent(
        U=Ur,
        S=S[:rank].clamp_min(0).contiguous(),
        rank=rank,
        correction_energy_capture=capture,
        tail_relative_frobenius=float(np.sqrt(max(0.0, 1.0 - capture))),
        top_gram_max_abs=float((gram - eye).abs().max()),
    )


def apply_full_linear(
    x: torch.Tensor,
    sigma: float,
    gamma: float,
    conditional: LowRankResolvent,
    unconditional: LowRankResolvent,
) -> torch.Tensor:
    """L_gamma(sigma)x for the full non-commuting Gaussian CFG ODE."""
    return float(sigma) * (
        (1.0 + gamma) * conditional.apply(x, sigma)
        - gamma * unconditional.apply(x, sigma)
    )


def apply_full_forcing(
    delta: torch.Tensor,
    sigma: float,
    gamma: float,
    unconditional: LowRankResolvent,
) -> torch.Tensor:
    """Centered mean forcing -gamma*sigma*R_uc(sigma)(mu_c-mu_uc)."""
    return -gamma * float(sigma) * unconditional.apply(delta, sigma)


def full_heun_particular(
    sigmas: np.ndarray,
    checkpoint_indices: Iterable[int],
    gamma: float,
    delta: torch.Tensor,
    conditional: LowRankResolvent,
    unconditional: LowRankResolvent,
) -> dict[int, torch.Tensor]:
    """Integrate the full mean-shift particular solution from zero."""
    checkpoints = sorted(set(checkpoint_indices))
    state = torch.zeros_like(delta)
    out: dict[int, torch.Tensor] = {}
    checkpoint_set = set(checkpoints)
    for step in range(checkpoints[-1]):
        a, b = float(sigmas[step]), float(sigmas[step + 1])
        h = b - a
        d1 = apply_full_linear(state, a, gamma, conditional, unconditional)
        d1 = d1 + apply_full_forcing(delta, a, gamma, unconditional)
        predicted = state + h * d1
        d2 = apply_full_linear(predicted, b, gamma, conditional, unconditional)
        d2 = d2 + apply_full_forcing(delta, b, gamma, unconditional)
        state = state + 0.5 * h * (d1 + d2)
        if step + 1 in checkpoint_set:
            out[step + 1] = state.clone()
    return out


def full_heun_step_transpose(
    vectors: torch.Tensor,
    sigma_a: float,
    sigma_b: float,
    gamma: float,
    conditional: LowRankResolvent,
    unconditional: LowRankResolvent,
) -> torch.Tensor:
    """Apply the transpose of one homogeneous full-Gaussian Heun step."""
    h = float(sigma_b) - float(sigma_a)
    l1_v = apply_full_linear(vectors, sigma_a, gamma, conditional, unconditional)
    l2_v = apply_full_linear(vectors, sigma_b, gamma, conditional, unconditional)
    l1_l2_v = apply_full_linear(l2_v, sigma_a, gamma, conditional, unconditional)
    return vectors + 0.5 * h * (l1_v + l2_v + h * l1_l2_v)


def full_heun_adjoint_rows(
    sigmas: np.ndarray,
    checkpoint_indices: Iterable[int],
    output_vectors: torch.Tensor,
    gamma: float,
    conditional: LowRankResolvent,
    unconditional: LowRankResolvent,
) -> dict[int, torch.Tensor]:
    """Return G(sigma)^T output_vectors at all requested checkpoints.

    All active checkpoints are batched together.  A returned tensor has shape
    ``(d, k)`` and its column i is the pixel-space row vector governing the i-th
    output coefficient.
    """
    checkpoints = sorted(set(checkpoint_indices))
    pending = set(checkpoints)
    active: torch.Tensor | None = None
    labels: list[int] = []
    k = output_vectors.shape[1]
    for step in range(checkpoints[-1] - 1, -1, -1):
        checkpoint = step + 1
        if checkpoint in pending:
            active = output_vectors.clone() if active is None else torch.cat([active, output_vectors], dim=1)
            labels.append(checkpoint)
        if active is not None:
            active = full_heun_step_transpose(
                active,
                float(sigmas[step]),
                float(sigmas[step + 1]),
                gamma,
                conditional,
                unconditional,
            )
    if active is None or len(labels) != len(checkpoints):
        raise RuntimeError("failed to initialize all adjoint checkpoints")
    return {label: active[:, block * k : (block + 1) * k] for block, label in enumerate(labels)}


def projected_eigenvalues(
    basis: torch.Tensor,
    operator_U: torch.Tensor,
    operator_S: torch.Tensor,
    operator_norms: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rayleigh values diag(basis^T Sigma basis) without forming Sigma."""
    overlap = operator_U.T @ basis
    if operator_norms is not None:
        overlap = overlap / operator_norms.unsqueeze(1)
    return (operator_S.clamp_min(0).unsqueeze(1) * overlap.square()).sum(dim=0)


def row_comparison(
    prediction_gain: float,
    anchor: torch.Tensor,
    reference_row: torch.Tensor,
) -> dict[str, float]:
    """Compare gain*anchor^T with an arbitrary reference row exactly."""
    pred_norm = abs(float(prediction_gain))
    ref_norm = float(torch.linalg.vector_norm(reference_row))
    dot = float(prediction_gain * torch.dot(anchor, reference_row))
    diff_sq = max(0.0, pred_norm**2 + ref_norm**2 - 2.0 * dot)
    denom = max(ref_norm, 1e-30)
    cosine_denom = max(pred_norm * ref_norm, 1e-30)
    return {
        "prediction_row_norm": pred_norm,
        "reference_row_norm": ref_norm,
        "row_diff_norm": float(np.sqrt(diff_sq)),
        "homogeneous_relative_error": float(np.sqrt(diff_sq) / denom),
        "homogeneous_cosine": dot / cosine_denom,
        "row_dot": dot,
    }

