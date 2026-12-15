"""Per-step cubic regulation; retained from the evaluated implementation."""

import os
from typing import Sequence
import torch


class CubicPCDamping:
    """``c <- c / sqrt(1 + 2 alpha w_k(sigma) z_k^2)`` per selected PC column.

    The closed-form solution of ``dc/dtau = -(alpha w / s^2) c^3`` over one unit of
    tau, with ``z = c / s`` and ``s^2 = lambda_k + sigma^2``.  Solving the flow
    exactly rather than taking an explicit Euler step matters: Euler gives
    ``1 - alpha w z^2``, which turns negative at ``z = sqrt(2) z_max`` and flips the
    sign of the coefficient, which is the artifact this operator exists to prevent.
    The closed form keeps the gain in (0, 1] for every input.

    Three properties the caller depends on:

    * There is no setting of ``z_max`` that is the identity, unlike ``k = 1`` for the
      contraction.  The gain tends to 1 as ``z_max`` grows and is exactly 1 only
      where the coefficient is 0, so the old bit-exact self test does not carry over.
    * Each PC has its own gain, computed from its own ``z_k``.  A sample that is
      extreme along one direction is not damped along the others.
    * ``c^-2`` accumulates additively across steps, so the whole active window is
      equivalent to one application with dose ``T = 2 alpha W``.  Normalizing
      ``W = 1`` per PC makes ``z_max = 1 / sqrt(2 alpha)`` the ceiling on the output
      coefficient in units of ``s`` at the reference sigma, independent of how many
      steps the schedule happens to have.

    The reference scale is taken at the lowest active sigma.  With no sigma window
    that is the last schedule step, so ``s_ref^2 = lambda_k + sigma_min^2`` is the
    data variance to four decimal places and ``z_max`` reads as a multiple of the
    data standard deviation.  Under a window it is the scale at the cut instead, so
    the same ``z_max`` means a different ceiling: at sigma > 8.28 the PC0 reference
    rises from 16.56 to 18.52.  It is recorded for that reason, since the physical
    quantity is ``z_max * s_ref``.  Two runs with different windows are comparable
    through the ceiling, not through ``z_max``.
    """

    def __init__(
        self,
        basis_path: str,
        z_max: float,
        device: torch.device,
        flat_dim: int,
        schedule: torch.Tensor,
        active_steps: Sequence[int],
    ):
        payload = torch.load(basis_path, map_location="cpu")
        U = payload["U"]
        mean = payload["mean"]
        eigenvalues = payload["eigenvalues"]
        if U.shape[0] != flat_dim or mean.numel() != flat_dim:
            raise ValueError(
                f"basis dimension mismatch: U {tuple(U.shape)}, mean {mean.numel()}, "
                f"expected first dim {flat_dim}"
            )
        if eigenvalues.numel() != U.shape[1]:
            raise ValueError(
                f"basis has {U.shape[1]} columns but {eigenvalues.numel()} "
                "eigenvalues; the weights cannot be derived"
            )
        if not z_max > 0.0:
            raise ValueError(f"z_max must be positive, got {z_max}")
        if not active_steps:
            raise ValueError("cubic damping needs at least one active step")

        self.U = U.to(device, torch.float64).contiguous()
        self.mean = mean.to(device, torch.float64).reshape(-1)
        self.eigenvalues = eigenvalues.to(device, torch.float64).reshape(-1)
        self.z_max = float(z_max)
        self.alpha = 1.0 / (2.0 * self.z_max**2)
        self.selected = list(payload["selected"])
        self.shrink_pcs = payload["shrink_pcs"]
        self.basis_path = os.path.abspath(basis_path)
        self.source_covariance = payload.get("source_covariance")
        self.source_mean = payload.get("source_mean")
        self.active_steps = list(active_steps)

        # Per-step, per-PC weights. sigma is descending over the active steps, so the
        # last row is the lowest sigma and supplies the reference scale.
        sigma = schedule.to(device, torch.float64)[self.active_steps].reshape(-1, 1)
        self.scale_sq = self.eigenvalues[None, :] + sigma.square()
        omega = sigma.square() / self.scale_sq.square()
        self.reference_scale_sq = self.scale_sq[-1:, :]
        denominator = (omega * self.reference_scale_sq / self.scale_sq).sum(
            dim=0, keepdim=True
        )
        self.weights = omega / denominator
        self.two_alpha_w = 2.0 * self.alpha * self.weights
        self.step_row = {step: row for row, step in enumerate(self.active_steps)}
        self.reference_sigma = float(sigma[-1, 0])
        self.reset_stats()

    def reset_stats(self) -> None:
        zeros = torch.zeros_like(self.eigenvalues)
        self._applications = 0
        self._gain_sum = zeros.clone()
        self._low_gain = zeros.clone()
        self._max_z = zeros.clone()

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, step: int) -> torch.Tensor:
        row = self.step_row.get(int(step))
        if row is None:
            return x
        shape = x.shape
        flat = x.reshape(shape[0], -1).to(torch.float64)
        coords = (flat - self.mean[None, :]) @ self.U
        z_sq = coords.square() / self.scale_sq[row][None, :]
        gain = torch.rsqrt(1.0 + self.two_alpha_w[row][None, :] * z_sq)

        self._applications += int(gain.shape[0])
        self._gain_sum += gain.sum(dim=0)
        self._low_gain += (gain < 0.9).sum(dim=0).to(gain.dtype)
        self._max_z = torch.maximum(self._max_z, z_sq.amax(dim=0).sqrt())

        flat = flat + ((gain - 1.0) * coords) @ self.U.T
        return flat.reshape(shape)

    def config(self) -> dict:
        return {
            "kind": "per_step_uncond_pc_cubic_damping",
            "z_max": self.z_max,
            "alpha": self.alpha,
            "W": 1.0,
            "gain": "g = 1 / sqrt(1 + 2 alpha w_k(sigma) z_k^2), z_k = c_k / sqrt(lambda_k + sigma^2)",
            "weight_profile": (
                "omega_k(sigma) = sigma^2 / (lambda_k + sigma^2)^2, proportional to "
                "the product of the signal and noise fractions of the coefficient "
                "variance; peaks at sigma = sqrt(lambda_k), where the two are equal"
            ),
            "weight_normalization": (
                "per PC, sum_i w_ik s_ref_k^2 / s_ik^2 = 1, so the dose is "
                "T = 2 alpha and z_max = 1 / sqrt(2 alpha) regardless of step count"
            ),
            "reference_sigma": self.reference_sigma,
            "eigenvalues": [round(float(v), 6) for v in self.eigenvalues],
            "sigma_peak": [round(float(v) ** 0.5, 6) for v in self.eigenvalues],
            "weights": [[round(float(v), 8) for v in row] for row in self.weights],
            "shrink_pcs": self.shrink_pcs,
            "selected": self.selected,
            "n_eigenvectors": len(self.selected),
            "basis_path": self.basis_path,
            "source_covariance": self.source_covariance,
            "source_mean": self.source_mean,
        }

    def stats(self) -> dict:
        """Realized dose. Unlike ``k**11`` this is not known before the run."""
        if self._applications == 0:
            return {"applications": 0}
        return {
            "kind": "per_step_uncond_pc_cubic_damping",
            "applications": self._applications,
            "note": "per application, not cumulative over the active window",
            "mean_gain_per_pc": [
                round(float(v), 6) for v in self._gain_sum / self._applications
            ],
            "fraction_gain_below_0.9_per_pc": [
                round(float(v), 6) for v in self._low_gain / self._applications
            ],
            "max_abs_z_per_pc": [round(float(v), 6) for v in self._max_z],
        }
