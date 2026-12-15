import math
from typing import Sequence
import numpy as np

def analytic_cfg_affines(
    lambda_c: np.ndarray,
    lambda_uc: np.ndarray,
    gammas: Sequence[float],
    sigma_max: float,
    integration_steps: int,
    sigma_floor: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact homogeneous gains and a high-accuracy ODE integral for the affine term."""
    lc = np.maximum(np.asarray(lambda_c, dtype=np.float64), np.finfo(np.float64).tiny)[None, :]
    lu = np.maximum(np.asarray(lambda_uc, dtype=np.float64), np.finfo(np.float64).tiny)[None, :]
    gamma = np.asarray(gammas, dtype=np.float64)[:, None]
    terminal_variance = float(sigma_max) ** 2
    log_h = (
        np.log(lc)
        - np.log(lc + terminal_variance)
        + np.log(lu + terminal_variance)
        - np.log(lu)
    )
    log_gain = 0.5 * (np.log(lc) - np.log(lc + terminal_variance)) + 0.5 * gamma * log_h
    if np.max(log_gain) > math.log(np.finfo(np.float32).max) - 2:
        raise FloatingPointError("analytic CFG gain exceeds the float32 reconstruction range")
    gain = np.exp(log_gain)

    shift = np.zeros_like(gain)
    tau_start = math.log(float(sigma_max))
    tau_stop = math.log(float(sigma_floor))
    step = (tau_stop - tau_start) / integration_steps

    def derivative(log_sigma: float, value: np.ndarray) -> np.ndarray:
        sigma_squared = math.exp(2.0 * log_sigma)
        drift = sigma_squared / (lc + sigma_squared) - gamma * sigma_squared * (
            lc - lu
        ) / ((lc + sigma_squared) * (lu + sigma_squared))
        forcing = -gamma * sigma_squared / (lu + sigma_squared)
        return drift * value + forcing

    for index in range(integration_steps):
        left = tau_start + index * step
        middle = left + 0.5 * step
        right = left + step
        k1 = derivative(left, shift)
        k2 = derivative(middle, shift + 0.5 * step * k1)
        k3 = derivative(middle, shift + 0.5 * step * k2)
        k4 = derivative(right, shift + step * k3)
        shift += step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    if not np.isfinite(gain).all() or not np.isfinite(shift).all():
        raise FloatingPointError("non-finite analytic CFG affine coefficients")
    return gain, shift

