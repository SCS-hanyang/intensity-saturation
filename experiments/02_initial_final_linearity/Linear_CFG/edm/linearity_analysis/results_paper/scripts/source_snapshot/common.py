#!/usr/bin/env python3
"""Shared numerical utilities for the eigenmode trajectory experiment."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import torch


IMAGE_SHAPE = (3, 64, 64)
DIM = int(np.prod(IMAGE_SHAPE))
DEFAULT_NUM_STEPS = 32
DEFAULT_SIGMA_MIN = 0.002
DEFAULT_SIGMA_MAX = 80.0
DEFAULT_RHO = 7.0
EPS = 1e-12


def build_sigma_schedule(
    num_steps: int = DEFAULT_NUM_STEPS,
    sigma_min: float = DEFAULT_SIGMA_MIN,
    sigma_max: float = DEFAULT_SIGMA_MAX,
    rho: float = DEFAULT_RHO,
) -> np.ndarray:
    """Return the EDM/Karras grid with a trailing zero."""
    step = np.arange(num_steps, dtype=np.float64)
    sigmas = (
        sigma_max ** (1.0 / rho)
        + step / (num_steps - 1)
        * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
    ) ** rho
    return np.concatenate([sigmas, np.zeros(1, dtype=np.float64)])


def discover_classes(stats_root: Path) -> list[int]:
    classes = []
    for path in stats_root.glob("class_*"):
        try:
            class_idx = int(path.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if (path / "mean.pt").is_file() and (path / "covariance.pt").is_file():
            classes.append(class_idx)
    return sorted(classes)


def parse_classes(items: Sequence[str] | None, available: Sequence[int]) -> list[int]:
    if not items:
        return list(available)
    chosen: set[int] = set()
    for item in items:
        for part in item.split(","):
            token = part.strip()
            if not token:
                continue
            if "-" in token:
                lo_text, hi_text = token.split("-", 1)
                lo, hi = int(lo_text), int(hi_text)
                chosen.update(range(lo, hi + 1))
            else:
                chosen.add(int(token))
    missing = sorted(chosen.difference(available))
    if missing:
        raise ValueError(f"requested classes lack statistics: {missing}")
    return sorted(chosen)


def canonical_json(data: Mapping[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(data: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def save_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    tmp.replace(path)


def save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_or_cache_basis(
    class_idx: int,
    stats_root: Path,
    cache_root: Path,
    top_k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Load top eigenvectors, eigenvalues, and mean without retaining the full SVD."""
    cache_path = cache_root / f"class_{class_idx:03d}_top{top_k}.npz"
    if cache_path.is_file():
        with np.load(cache_path) as data:
            return (
                data["u_top"].astype(np.float32),
                data["lambda_top"].astype(np.float64),
                data["mu"].astype(np.float32),
                {
                    "orthogonality_max_abs": float(data["orthogonality_max_abs"]),
                    "minimum_eigenvalue": float(data["minimum_eigenvalue"]),
                },
            )

    class_dir = stats_root / f"class_{class_idx}"
    mean_obj = _torch_load(class_dir / "mean.pt")
    mean = torch.as_tensor(mean_obj).detach().cpu().reshape(-1).float()
    cov_obj = _torch_load(class_dir / "covariance.pt")
    if not isinstance(cov_obj, (tuple, list)) or len(cov_obj) < 2:
        raise TypeError(f"{class_dir / 'covariance.pt'} must contain an SVD tuple")
    u_full = torch.as_tensor(cov_obj[0]).detach().cpu()
    values = torch.as_tensor(cov_obj[1]).detach().cpu().reshape(-1)
    if u_full.ndim != 2 or u_full.shape[0] != mean.numel():
        raise ValueError(f"class {class_idx}: incompatible U shape {tuple(u_full.shape)}")
    if top_k > min(u_full.shape[1], values.numel()):
        raise ValueError(f"class {class_idx}: top_k={top_k} exceeds stored rank")

    u_top_t = u_full[:, :top_k].float().contiguous()
    lambda_t = values[:top_k].double().contiguous()
    gram = u_top_t.double().T @ u_top_t.double()
    orth_error = float((gram - torch.eye(top_k, dtype=torch.float64)).abs().max())
    min_lambda = float(lambda_t.min())
    if min_lambda < -1e-7:
        raise ValueError(f"class {class_idx}: negative leading eigenvalue {min_lambda}")
    if bool(torch.any(lambda_t[:-1] < lambda_t[1:] - 1e-8)):
        raise ValueError(f"class {class_idx}: eigenvalues are not descending")

    u_top = u_top_t.numpy()
    lambda_top = np.maximum(lambda_t.numpy(), 0.0)
    mu = mean.numpy()
    save_npz(
        cache_path,
        u_top=u_top,
        lambda_top=lambda_top,
        mu=mu,
        orthogonality_max_abs=np.asarray(orth_error),
        minimum_eigenvalue=np.asarray(min_lambda),
    )
    del cov_obj, u_full, values, u_top_t, lambda_t, mean_obj, mean
    gc.collect()
    return u_top, lambda_top, mu, {
        "orthogonality_max_abs": orth_error,
        "minimum_eigenvalue": min_lambda,
    }


def make_latents(seeds: Iterable[int]) -> torch.Tensor:
    """Draw each EDM latent from its own CPU generator."""
    seed_list = [int(seed) for seed in seeds]
    out = torch.empty((len(seed_list), *IMAGE_SHAPE), dtype=torch.float32)
    for row, seed in enumerate(seed_list):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        out[row] = torch.randn(IMAGE_SHAPE, generator=generator)
    return out


def project_centered(x: torch.Tensor, mu: torch.Tensor, u_top: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(x.shape[0], -1)
    return (flat - mu.reshape(1, -1)) @ u_top


def _mean_at(mean: np.ndarray | None, step: int, n_samples: int, top_k: int) -> np.ndarray:
    if mean is None:
        return np.zeros((n_samples, top_k), dtype=np.float64)
    if mean.ndim == 2:
        return np.broadcast_to(mean[step], (n_samples, top_k))
    if mean.ndim == 3:
        return mean[:, step, :]
    raise ValueError(f"mean path must have 2 or 3 dimensions, got {mean.shape}")


def scalar_heun_trajectory(
    initial_coeff: np.ndarray,
    sigmas: np.ndarray,
    eigenvalues: np.ndarray,
    mean_state: np.ndarray | None = None,
    mean_euler: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Run fixed- or dynamic-mean Gaussian Heun dynamics in independent modes."""
    initial_coeff = np.asarray(initial_coeff, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
    n_samples, top_k = initial_coeff.shape
    num_steps = sigmas.size - 1
    if mean_state is not None and mean_state.shape[-2:] != (num_steps + 1, top_k):
        raise ValueError(f"mean_state has incompatible shape {mean_state.shape}")
    if mean_euler is not None and mean_euler.shape[-2:] != (num_steps - 1, top_k):
        raise ValueError(f"mean_euler has incompatible shape {mean_euler.shape}")

    states = np.empty((n_samples, num_steps + 1, top_k), dtype=np.float64)
    denoised = np.empty((n_samples, num_steps, top_k), dtype=np.float64)
    euler_states = np.empty((n_samples, num_steps - 1, top_k), dtype=np.float64)
    corrector_denoised = np.empty((n_samples, num_steps - 1, top_k), dtype=np.float64)
    states[:, 0, :] = initial_coeff
    current = initial_coeff.copy()

    for step in range(num_steps):
        sigma_cur = float(sigmas[step])
        sigma_next = float(sigmas[step + 1])
        delta = sigma_next - sigma_cur
        h_cur = eigenvalues / (eigenvalues + sigma_cur**2)
        center_cur = _mean_at(mean_state, step, n_samples, top_k)
        d0 = h_cur * current + (1.0 - h_cur) * center_cur
        denoised[:, step, :] = d0
        drift0 = (current - d0) / sigma_cur
        proposal = current + delta * drift0
        if step < num_steps - 1:
            euler_states[:, step, :] = proposal
            h_next = eigenvalues / (eigenvalues + sigma_next**2)
            center_next = _mean_at(mean_euler, step, n_samples, top_k)
            d1 = h_next * proposal + (1.0 - h_next) * center_next
            corrector_denoised[:, step, :] = d1
            drift1 = (proposal - d1) / sigma_next
            next_state = current + 0.5 * delta * (drift0 + drift1)
        else:
            next_state = proposal
        states[:, step + 1, :] = next_state
        current = next_state

    return {
        "state_coeff": states,
        "denoised_coeff": denoised,
        "euler_state_coeff": euler_states,
        "corrector_denoised_coeff": corrector_denoised,
    }


def leave_one_out_mean(values: np.ndarray) -> np.ndarray:
    """Return a per-sample mean path computed from every other sample."""
    values = np.asarray(values, dtype=np.float64)
    n_samples = values.shape[0]
    if n_samples < 2:
        raise ValueError("leave-one-out mean needs at least two samples")
    total = values.sum(axis=0, keepdims=True)
    return (total - values) / float(n_samples - 1)


def _column_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_centered = x - x.mean(axis=0, keepdims=True)
    y_centered = y - y.mean(axis=0, keepdims=True)
    covariance = np.mean(x_centered * y_centered, axis=0)
    denominator = np.sqrt(np.mean(x_centered**2, axis=0) * np.mean(y_centered**2, axis=0))
    out = np.divide(covariance, denominator, out=np.full_like(covariance, np.nan), where=denominator > EPS)
    equal_constant = (denominator <= EPS) & (np.sqrt(np.mean((x - y) ** 2, axis=0)) <= EPS)
    out[equal_constant] = 1.0
    return out


def _ordinal_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, axis=0, kind="mergesort")
    ranks = np.empty(order.shape, dtype=np.float64)
    rank_values = np.broadcast_to(np.arange(values.shape[0], dtype=np.float64)[:, None], order.shape)
    np.put_along_axis(ranks, order, rank_values, axis=0)
    return ranks


def metric_bundle(actual: np.ndarray, predicted: np.ndarray, eigenvalues: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute paired metrics over axis zero for arrays shaped [sample, ..., rank]."""
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape or actual.ndim < 2:
        raise ValueError(f"metric inputs have incompatible shapes {actual.shape}, {predicted.shape}")
    original_tail = actual.shape[1:]
    n_samples = actual.shape[0]
    flat_actual = actual.reshape(n_samples, -1)
    flat_predicted = predicted.reshape(n_samples, -1)
    residual = flat_predicted - flat_actual
    rms_actual = np.sqrt(np.mean(flat_actual**2, axis=0))
    rmse = np.sqrt(np.mean(residual**2, axis=0))
    denominator = np.maximum(rms_actual, EPS)

    corr = _column_corr(flat_predicted, flat_actual)
    ranks_pred = _ordinal_ranks(flat_predicted)
    ranks_actual = _ordinal_ranks(flat_actual)
    spearman = _column_corr(ranks_pred, ranks_actual)
    pred_centered = flat_predicted - flat_predicted.mean(axis=0, keepdims=True)
    actual_centered = flat_actual - flat_actual.mean(axis=0, keepdims=True)
    pred_variance = np.mean(pred_centered**2, axis=0)
    covariance = np.mean(pred_centered * actual_centered, axis=0)
    slope = np.divide(covariance, pred_variance, out=np.full_like(covariance, np.nan), where=pred_variance > EPS)
    intercept = flat_actual.mean(axis=0) - slope * flat_predicted.mean(axis=0)
    sst = np.sum(actual_centered**2, axis=0)
    sse = np.sum(residual**2, axis=0)
    identity_r2 = 1.0 - np.divide(sse, sst, out=np.full_like(sse, np.nan), where=sst > EPS)

    rank_dim = original_tail[-1]
    if rank_dim != len(eigenvalues):
        raise ValueError("last metric dimension must match eigenvalues")
    lambda_scale = np.broadcast_to(np.sqrt(np.maximum(eigenvalues, EPS)), original_tail).reshape(-1)

    metrics = {
        "nrmse": rmse / denominator,
        "rmse_over_sqrt_lambda": rmse / lambda_scale,
        "bias_over_rms": residual.mean(axis=0) / denominator,
        "mae_over_rms": np.mean(np.abs(residual), axis=0) / denominator,
        "median_abs_error_over_rms": np.median(np.abs(residual), axis=0) / denominator,
        "p10_abs_error_over_rms": np.percentile(np.abs(residual), 10, axis=0) / denominator,
        "p90_abs_error_over_rms": np.percentile(np.abs(residual), 90, axis=0) / denominator,
        "pearson_r2": corr**2,
        "spearman": spearman,
        "identity_r2": identity_r2,
        "slope_predicted_to_actual": slope,
        "intercept_over_rms": intercept / denominator,
        "sign_agreement": np.mean(np.signbit(flat_predicted) == np.signbit(flat_actual), axis=0),
        "rms_actual": rms_actual,
        "rms_predicted": np.sqrt(np.mean(flat_predicted**2, axis=0)),
    }
    return {key: value.reshape(original_tail) for key, value in metrics.items()}


def add_prefixed(target: Dict[str, np.ndarray], prefix: str, values: Mapping[str, np.ndarray]) -> None:
    for key, value in values.items():
        target[f"{prefix}.{key}"] = np.asarray(value)


def analyze_projected_trajectory(
    state_coeff: np.ndarray,
    model_denoised_coeff: np.ndarray,
    euler_state_coeff: np.ndarray,
    model_corrector_denoised_coeff: np.ndarray,
    sigmas: np.ndarray,
    eigenvalues: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build fixed/dynamic predictions and all requested per-class metrics."""
    state = np.asarray(state_coeff, dtype=np.float64)
    model_d = np.asarray(model_denoised_coeff, dtype=np.float64)
    euler = np.asarray(euler_state_coeff, dtype=np.float64)
    model_d2 = np.asarray(model_corrector_denoised_coeff, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)
    lam = np.asarray(eigenvalues, dtype=np.float64)
    n_samples, num_states, top_k = state.shape
    num_steps = num_states - 1
    if model_d.shape != (n_samples, num_steps, top_k):
        raise ValueError("model predictor coefficient shape mismatch")
    if euler.shape != (n_samples, num_steps - 1, top_k) or model_d2.shape != euler.shape:
        raise ValueError("model corrector coefficient shape mismatch")

    h = lam[None, :] / (lam[None, :] + sigmas[:-1, None] ** 2)
    fixed_teacher = state[:, :-1, :] * h[None, :, :]
    fixed_corrector = euler * h[None, 1:, :]
    fixed_free = scalar_heun_trajectory(state[:, 0, :], sigmas, lam)

    mean_state = state.mean(axis=0)
    mean_euler = euler.mean(axis=0)
    se_state = state.std(axis=0, ddof=1) / math.sqrt(n_samples)
    se_euler = euler.std(axis=0, ddof=1) / math.sqrt(n_samples)
    loo_state = leave_one_out_mean(state)
    loo_euler = leave_one_out_mean(euler)

    dynamic_teacher_full = (
        state[:, :-1, :] * h[None, :, :]
        + (1.0 - h[None, :, :]) * mean_state[None, :-1, :]
    )
    dynamic_corrector_full = (
        euler * h[None, 1:, :]
        + (1.0 - h[None, 1:, :]) * mean_euler[None, :, :]
    )
    dynamic_teacher_loo = (
        state[:, :-1, :] * h[None, :, :]
        + (1.0 - h[None, :, :]) * loo_state[:, :-1, :]
    )
    dynamic_corrector_loo = (
        euler * h[None, 1:, :]
        + (1.0 - h[None, 1:, :]) * loo_euler
    )
    dynamic_free_full = scalar_heun_trajectory(
        state[:, 0, :], sigmas, lam, mean_state=mean_state, mean_euler=mean_euler
    )
    dynamic_free_loo = scalar_heun_trajectory(
        state[:, 0, :], sigmas, lam, mean_state=loo_state, mean_euler=loo_euler
    )

    final = np.broadcast_to(state[:, -1:, :], state.shape)
    convergence = metric_bundle(final, state, lam)

    fixed_metrics: Dict[str, np.ndarray] = {}
    add_prefixed(fixed_metrics, "local_predictor", metric_bundle(model_d, fixed_teacher, lam))
    add_prefixed(fixed_metrics, "local_corrector", metric_bundle(model_d2, fixed_corrector, lam))
    add_prefixed(fixed_metrics, "free_trajectory", metric_bundle(state, fixed_free["state_coeff"], lam))
    add_prefixed(fixed_metrics, "convergence_to_final", convergence)
    fixed_metrics["mean_path.actual"] = mean_state
    fixed_metrics["mean_path.gaussian_free"] = fixed_free["state_coeff"].mean(axis=0)
    fixed_metrics["mean_path.residual"] = mean_state - fixed_free["state_coeff"].mean(axis=0)

    dynamic_metrics: Dict[str, np.ndarray] = {}
    add_prefixed(dynamic_metrics, "local_predictor.full", metric_bundle(model_d, dynamic_teacher_full, lam))
    add_prefixed(dynamic_metrics, "local_predictor.loo", metric_bundle(model_d, dynamic_teacher_loo, lam))
    add_prefixed(dynamic_metrics, "local_corrector.full", metric_bundle(model_d2, dynamic_corrector_full, lam))
    add_prefixed(dynamic_metrics, "local_corrector.loo", metric_bundle(model_d2, dynamic_corrector_loo, lam))
    add_prefixed(dynamic_metrics, "free_trajectory.full", metric_bundle(state, dynamic_free_full["state_coeff"], lam))
    add_prefixed(dynamic_metrics, "free_trajectory.loo", metric_bundle(state, dynamic_free_loo["state_coeff"], lam))
    add_prefixed(dynamic_metrics, "convergence_to_final", convergence)
    dynamic_metrics["mean_path.full"] = mean_state
    dynamic_metrics["mean_path.standard_error"] = se_state
    dynamic_metrics["mean_path.euler_full"] = mean_euler
    dynamic_metrics["mean_path.euler_standard_error"] = se_euler
    dynamic_metrics["mean_path.fixed_gaussian_residual"] = fixed_metrics["mean_path.residual"]
    dynamic_metrics["delta.local_predictor.nrmse_full_minus_fixed"] = (
        dynamic_metrics["local_predictor.full.nrmse"] - fixed_metrics["local_predictor.nrmse"]
    )
    dynamic_metrics["delta.local_predictor.bias_abs_full_minus_fixed"] = (
        np.abs(dynamic_metrics["local_predictor.full.bias_over_rms"])
        - np.abs(fixed_metrics["local_predictor.bias_over_rms"])
    )
    dynamic_metrics["delta.free_trajectory.nrmse_full_minus_fixed"] = (
        dynamic_metrics["free_trajectory.full.nrmse"] - fixed_metrics["free_trajectory.nrmse"]
    )

    fixed_raw = {
        "teacher_denoised_coeff": fixed_teacher.astype(np.float32),
        "teacher_corrector_denoised_coeff": fixed_corrector.astype(np.float32),
        **{f"free_{key}": value.astype(np.float32) for key, value in fixed_free.items()},
    }
    dynamic_raw = {
        "mean_state_full": mean_state.astype(np.float32),
        "mean_state_standard_error": se_state.astype(np.float32),
        "mean_euler_full": mean_euler.astype(np.float32),
        "mean_euler_standard_error": se_euler.astype(np.float32),
        "teacher_denoised_coeff_full": dynamic_teacher_full.astype(np.float32),
        "teacher_denoised_coeff_loo": dynamic_teacher_loo.astype(np.float32),
        "teacher_corrector_denoised_coeff_full": dynamic_corrector_full.astype(np.float32),
        "teacher_corrector_denoised_coeff_loo": dynamic_corrector_loo.astype(np.float32),
        **{f"free_full_{key}": value.astype(np.float32) for key, value in dynamic_free_full.items()},
        **{f"free_loo_{key}": value.astype(np.float32) for key, value in dynamic_free_loo.items()},
    }
    return fixed_metrics, dynamic_metrics, fixed_raw, dynamic_raw
