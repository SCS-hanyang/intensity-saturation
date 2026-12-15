#!/usr/bin/env python3
"""Predict CFG RIS masks from paired initial noise with linear-CFG models."""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

try:
    from .cfg_ris_overlap_common import (
        DEFAULT_CFG_RESULTS_ROOT,
        METHOD_IDS,
        PREDICTOR_SPECS,
        THRESHOLD_OFFSETS,
        TOP_K_VALUES,
        class_weight_paths,
        discover_class_weights,
        expected_count_shape,
        format_weight,
    )
    from .ris_overlap_common import (
        COVERAGE_THRESHOLDS,
        DEFAULT_DATA_ROOT,
        DIMENSION,
        IMAGE_SHAPE,
        RIS_THRESHOLDS,
        atomic_json,
        atomic_savez,
        build_sigma_schedule,
        load_json,
        make_initial_noise,
        resolve_device,
        ris_mask,
        torch_load,
    )
except ImportError:
    from cfg_ris_overlap_common import (
        DEFAULT_CFG_RESULTS_ROOT,
        METHOD_IDS,
        PREDICTOR_SPECS,
        THRESHOLD_OFFSETS,
        TOP_K_VALUES,
        class_weight_paths,
        discover_class_weights,
        expected_count_shape,
        format_weight,
    )
    from ris_overlap_common import (
        COVERAGE_THRESHOLDS,
        DEFAULT_DATA_ROOT,
        DIMENSION,
        IMAGE_SHAPE,
        RIS_THRESHOLDS,
        atomic_json,
        atomic_savez,
        build_sigma_schedule,
        load_json,
        make_initial_noise,
        resolve_device,
        ris_mask,
        torch_load,
    )


DEFAULT_EQUATION_CACHE_ROOT = Path(
    "/path/to/workspace/Linear_CFG/edm/equation_accuracy/results/per_class"
)
DEFAULT_MEAN_SHIFT_CACHE_ROOT = Path(
    "/path/to/workspace/Linear_CFG/edm/mean_shift_concentration/results/raw"
)


def parse_float_list(text: str) -> tuple[float, ...]:
    values = tuple(float(token.strip()) for token in text.split(",") if token.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected comma-separated floats")
    return values


def load_mean(path: Path) -> torch.Tensor:
    value = torch_load(path)
    if isinstance(value, dict):
        tensors = [item for item in value.values() if isinstance(item, torch.Tensor)]
        if len(tensors) != 1:
            raise TypeError(f"cannot identify the mean tensor in {path}")
        value = tensors[0]
    mean = torch.as_tensor(value).reshape(-1).to(torch.float32).contiguous()
    if mean.numel() != DIMENSION:
        raise ValueError(f"unexpected mean shape in {path}: {tuple(mean.shape)}")
    return mean


def load_svd(path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, Any]:
    payload = torch_load(path, mmap=True)
    if not isinstance(payload, (tuple, list)) or len(payload) < 2:
        raise TypeError(f"covariance must contain SVD factors: {path}")
    basis_cpu = torch.as_tensor(payload[0])
    values_cpu = torch.as_tensor(payload[1]).reshape(-1)
    if tuple(basis_cpu.shape) != (DIMENSION, DIMENSION) or values_cpu.numel() != DIMENSION:
        raise ValueError(f"unexpected covariance shape in {path}")
    if bool(torch.any(values_cpu < -1e-7)):
        raise ValueError(f"negative covariance eigenvalue in {path}")
    basis = basis_cpu.to(device=device, dtype=torch.float32)
    values = values_cpu.to(device=device, dtype=torch.float32).clamp_min_(0)
    return basis, values, payload


@torch.inference_mode()
def projected_unconditional_diagonal(
    unconditional_basis: torch.Tensor,
    unconditional_values: torch.Tensor,
    conditional_basis: torch.Tensor,
    block_size: int,
) -> np.ndarray:
    """Compute diag(U_c^T Sigma_uc U_c) without materialising Sigma_uc."""
    dimension = conditional_basis.shape[1]
    output = torch.empty(dimension, dtype=torch.float64, device="cpu")
    for start in range(0, dimension, block_size):
        stop = min(start + block_size, dimension)
        overlap = unconditional_basis.T @ conditional_basis[:, start:stop]
        diagonal = (unconditional_values.unsqueeze(1) * overlap.square()).sum(dim=0)
        output[start:stop] = diagonal.to(device="cpu", dtype=torch.float64)
        del overlap, diagonal
    return output.numpy()


def validate_cached_cpc(
    path: Path,
    class_idx: int,
    conditional_values: np.ndarray,
    delta_pc: np.ndarray,
) -> tuple[np.ndarray, str]:
    with np.load(path) as source:
        keys = set(source.files)
        if {"lambda_c", "lambda_uc_projected", "delta_pc"} <= keys:
            if "class_id" in keys and int(source["class_id"]) != class_idx:
                raise ValueError(f"class mismatch in {path}")
            cached_conditional = source["lambda_c"].astype(np.float64)
            projected = source["lambda_uc_projected"].astype(np.float64)
            cached_delta = source["delta_pc"].astype(np.float64)
        elif {"lam_c", "lam_uc_proj", "delta_c"} <= keys:
            cached_conditional = source["lam_c"].astype(np.float64)
            projected = source["lam_uc_proj"].astype(np.float64)
            cached_delta = source["delta_c"].astype(np.float64)
        else:
            raise ValueError(f"{path} lacks a supported CPC cache schema")
    if cached_conditional.shape != conditional_values.shape or projected.shape != conditional_values.shape:
        raise ValueError(f"CPC cache shape mismatch in {path}")
    if not np.allclose(cached_conditional, conditional_values, rtol=2e-5, atol=1e-8):
        raise ValueError(f"conditional spectrum mismatch in {path}")
    if not np.allclose(cached_delta, delta_pc, rtol=2e-4, atol=2e-4):
        raise ValueError(f"conditional mean projection mismatch in {path}")
    if np.any(projected < 0) or not np.isfinite(projected).all():
        raise ValueError(f"invalid projected unconditional spectrum in {path}")
    return projected, str(path)


def load_or_compute_cpc_parameters(
    class_idx: int,
    conditional_basis: torch.Tensor,
    conditional_values: torch.Tensor,
    conditional_mean: torch.Tensor,
    unconditional_basis: torch.Tensor,
    unconditional_values: torch.Tensor,
    unconditional_mean: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    lambda_c = conditional_values.to(device="cpu", dtype=torch.float64).numpy()
    mean_delta = conditional_mean - unconditional_mean
    delta_pc = (conditional_basis.T @ mean_delta).to(device="cpu", dtype=torch.float64).numpy()
    local_cache = args.results_root / "operator_cache" / f"class_{class_idx:03d}.npz"
    cache_candidates = (
        local_cache,
        args.mean_shift_cache_root / f"class_{class_idx}.npz",
        args.mean_shift_cache_root / f"class_{class_idx:03d}.npz",
        args.equation_cache_root / f"class_{class_idx}.npz",
        args.equation_cache_root / f"class_{class_idx:03d}.npz",
    )
    lambda_uc: np.ndarray | None = None
    source_label = "computed"
    for candidate in cache_candidates:
        if candidate.is_file():
            lambda_uc, source_label = validate_cached_cpc(
                candidate, class_idx, lambda_c, delta_pc
            )
            break
    if lambda_uc is None:
        lambda_uc = projected_unconditional_diagonal(
            unconditional_basis,
            unconditional_values,
            conditional_basis,
            args.operator_block,
        )
    atomic_savez(
        local_cache,
        class_id=np.asarray(class_idx, dtype=np.int32),
        lambda_c=lambda_c,
        lambda_uc_projected=lambda_uc,
        delta_pc=delta_pc,
        source=np.asarray(source_label),
    )
    return lambda_c, lambda_uc, delta_pc, source_label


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


def heun_cfg_affines(
    lambda_c: np.ndarray,
    lambda_uc: np.ndarray,
    gammas: Sequence[float],
    schedule: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate the CPC-reduced affine ODE with the EDM Heun schedule."""
    lc = np.maximum(np.asarray(lambda_c, dtype=np.float64), 0.0)[None, :]
    lu = np.maximum(np.asarray(lambda_uc, dtype=np.float64), 0.0)[None, :]
    gamma = np.asarray(gammas, dtype=np.float64)[:, None]
    gain = np.ones((len(gammas), lc.shape[1]), dtype=np.float64)
    shift = np.zeros_like(gain)

    def terms(sigma: float) -> tuple[np.ndarray, np.ndarray]:
        sigma_squared = float(sigma) ** 2
        conditional_denominator = lc + sigma_squared
        unconditional_denominator = lu + sigma_squared
        drift = float(sigma) / conditional_denominator - gamma * float(sigma) * (
            lc - lu
        ) / (conditional_denominator * unconditional_denominator)
        forcing = -gamma * float(sigma) / unconditional_denominator
        return drift, forcing

    for step_index in range(len(schedule) - 1):
        sigma_current = float(schedule[step_index])
        sigma_next = float(schedule[step_index + 1])
        step_size = sigma_next - sigma_current
        drift_current, forcing_current = terms(sigma_current)
        gain_derivative = drift_current * gain
        shift_derivative = drift_current * shift + forcing_current
        proposed_gain = gain + step_size * gain_derivative
        proposed_shift = shift + step_size * shift_derivative
        if step_index < len(schedule) - 2:
            drift_next, forcing_next = terms(sigma_next)
            gain = gain + 0.5 * step_size * (
                gain_derivative + drift_next * proposed_gain
            )
            shift = shift + 0.5 * step_size * (
                shift_derivative + drift_next * proposed_shift + forcing_next
            )
        else:
            gain = proposed_gain
            shift = proposed_shift
    if not np.isfinite(gain).all() or not np.isfinite(shift).all():
        raise FloatingPointError("non-finite linear-CFG Heun affine coefficients")
    return gain, shift


@torch.inference_mode()
def linear_gaussian_denoise(
    flat_images: torch.Tensor,
    sigma: torch.Tensor,
    mean: torch.Tensor,
    basis: torch.Tensor,
    eigenvalues: torch.Tensor,
) -> torch.Tensor:
    centered = flat_images - mean.unsqueeze(0)
    coefficients = centered @ basis
    shrinkage = eigenvalues / (eigenvalues + sigma.square())
    return mean.unsqueeze(0) + (coefficients * shrinkage.unsqueeze(0)) @ basis.T


@torch.inference_mode()
def exact_linear_cfg_heun_batch(
    initial_noise: torch.Tensor,
    weights: torch.Tensor,
    schedule: torch.Tensor,
    conditional: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    unconditional: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Run full-basis Heun with the two linear denoisers in their own bases."""
    conditional_mean, conditional_basis, conditional_values = conditional
    unconditional_mean, unconditional_basis, unconditional_values = unconditional
    n_weights = len(weights)
    batch_size = len(initial_noise)
    dimension = initial_noise.shape[1]
    current = initial_noise.mul(schedule[0]).unsqueeze(0).expand(
        n_weights, batch_size, dimension
    ).clone()

    def guided_denoise(images: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        flat = images.reshape(n_weights * batch_size, dimension)
        denoised_conditional = linear_gaussian_denoise(
            flat,
            sigma,
            conditional_mean,
            conditional_basis,
            conditional_values,
        ).reshape(n_weights, batch_size, dimension)
        denoised_unconditional = linear_gaussian_denoise(
            flat,
            sigma,
            unconditional_mean,
            unconditional_basis,
            unconditional_values,
        ).reshape(n_weights, batch_size, dimension)
        return denoised_unconditional + weights[:, None, None] * (
            denoised_conditional - denoised_unconditional
        )

    for step_index in range(len(schedule) - 1):
        sigma_current = schedule[step_index]
        sigma_next = schedule[step_index + 1]
        denoised_current = guided_denoise(current, sigma_current)
        derivative_current = (current - denoised_current) / sigma_current
        proposed = current + (sigma_next - sigma_current) * derivative_current
        if step_index < len(schedule) - 2:
            denoised_next = guided_denoise(proposed, sigma_next)
            derivative_next = (proposed - denoised_next) / sigma_next
            current = current + (sigma_next - sigma_current) * 0.5 * (
                derivative_current + derivative_next
            )
        else:
            current = proposed
    return current


def update_overlap_counts(
    actual_masks: list[torch.Tensor],
    predicted: torch.Tensor,
    prediction_thresholds: list[float],
    weight_index: int,
    method_index: int,
    start: int,
    stop: int,
    predicted_count: np.ndarray,
    intersection_count: np.ndarray,
    union_count: np.ndarray,
) -> None:
    for threshold_index, prediction_threshold in enumerate(prediction_thresholds):
        predicted_mask = ris_mask(predicted, prediction_threshold)
        actual_mask = actual_masks[threshold_index]
        predicted_count[weight_index, threshold_index, method_index, start:stop] = (
            predicted_mask.sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
        )
        intersection_count[weight_index, threshold_index, method_index, start:stop] = (
            (actual_mask & predicted_mask).sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
        )
        union_count[weight_index, threshold_index, method_index, start:stop] = (
            (actual_mask | predicted_mask).sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
        )


def validate_weight_inputs(
    data_root: Path,
    class_idx: int,
    weights: Sequence[float],
    max_samples: int | None,
) -> tuple[list[np.ndarray], np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    config_path = data_root / f"class_{class_idx}" / "cfg_samples" / "config.json"
    config = load_json(config_path)
    if int(config.get("class_idx", -1)) != class_idx:
        raise ValueError(f"class mismatch in {config_path}")
    seed_meta = config.get("seeds", {})
    seed_start = int(seed_meta.get("start", config.get("seed_offset", 0)))
    arrays: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    n_samples: int | None = None
    for weight in weights:
        paths = class_weight_paths(data_root, class_idx, weight)
        meta = load_json(paths["meta"])
        if int(meta.get("class_idx", -1)) != class_idx or not math.isclose(
            float(meta.get("weight", math.nan)), float(weight), abs_tol=1e-9
        ):
            raise ValueError(f"class/weight mismatch in {paths['meta']}")
        final = np.load(paths["final"], mmap_mode="r")
        if final.ndim != 4 or tuple(final.shape[1:]) != IMAGE_SHAPE:
            raise ValueError(f"unexpected sample shape in {paths['final']}: {final.shape}")
        if int(meta.get("n_samples", -1)) != len(final):
            raise ValueError(f"sample count mismatch in {paths['meta']}")
        if n_samples is None:
            n_samples = len(final)
        elif len(final) != n_samples:
            raise ValueError(f"weight sample counts differ for class {class_idx}")
        arrays.append(final)
        metadata.append(meta)
    if n_samples is None:
        raise ValueError(f"class {class_idx} has no CFG samples")
    seed_count = int(seed_meta.get("n", config.get("n_samples", n_samples)))
    if seed_count != n_samples:
        raise ValueError(f"seed count mismatch in {config_path}")
    selected_n = n_samples if max_samples is None else min(n_samples, max_samples)
    seeds = np.arange(seed_start, seed_start + selected_n, dtype=np.int64)
    return arrays, seeds, config, metadata


@torch.inference_mode()
def analyze_class(
    class_idx: int,
    weights: Sequence[float],
    args: argparse.Namespace,
    device: torch.device,
    unconditional_basis: torch.Tensor,
    unconditional_values: torch.Tensor,
    unconditional_mean: torch.Tensor,
) -> dict[str, Any]:
    actual_arrays, seeds, config, weight_metadata = validate_weight_inputs(
        args.data_root, class_idx, weights, args.max_samples
    )
    n_samples = len(seeds)
    class_dir = args.data_root / f"class_{class_idx}"
    conditional_mean_cpu = load_mean(class_dir / "mean.pt")
    conditional_basis, conditional_values, covariance_payload = load_svd(
        class_dir / "covariance.pt", device
    )
    conditional_mean = conditional_mean_cpu.to(device)
    lambda_c, lambda_uc, delta_pc, cpc_source = load_or_compute_cpc_parameters(
        class_idx,
        conditional_basis,
        conditional_values,
        conditional_mean,
        unconditional_basis,
        unconditional_values,
        unconditional_mean,
        args,
    )

    num_steps = int(config.get("num_steps", 32))
    sigma_min = float(config.get("sigma_min", 0.002))
    sigma_max = float(config.get("sigma_max", 80.0))
    rho = float(config.get("rho", 7.0))
    schedule_tensor = build_sigma_schedule(num_steps, sigma_min, sigma_max, rho)
    schedule = schedule_tensor.numpy()
    gammas = np.asarray(weights, dtype=np.float64) - 1.0
    analytic_gain, analytic_shift = analytic_cfg_affines(
        lambda_c,
        lambda_uc,
        gammas,
        sigma_max,
        args.ode_integration_steps,
    )
    analytic_gain_device = torch.from_numpy(analytic_gain.astype(np.float32)).to(device)
    analytic_shift_device = torch.from_numpy(analytic_shift.astype(np.float32)).to(device)
    delta_device = torch.from_numpy(delta_pc.astype(np.float32)).to(device)
    top_basis = conditional_basis[:, : max(TOP_K_VALUES)]
    weights_device = torch.as_tensor(weights, dtype=torch.float32, device=device)
    schedule_device = schedule_tensor.to(device=device, dtype=torch.float32)

    count_shape = expected_count_shape(
        len(weights), len(args.ris_thresholds), n_samples
    )
    actual_count = np.zeros(
        (len(weights), len(args.ris_thresholds), n_samples), dtype=np.int16
    )
    predicted_count = np.zeros(count_shape, dtype=np.int16)
    intersection_count = np.zeros(count_shape, dtype=np.int16)
    union_count = np.zeros(count_shape, dtype=np.int16)
    method_index = {method_id: index for index, method_id in enumerate(METHOD_IDS)}

    started = time.perf_counter()
    for start in range(0, n_samples, args.batch_size):
        stop = min(start + args.batch_size, n_samples)
        noise = make_initial_noise(seeds[start:stop].tolist()).to(device)
        full_heun_by_weight = exact_linear_cfg_heun_batch(
            noise,
            weights_device,
            schedule_device,
            (conditional_mean, conditional_basis, conditional_values),
            (unconditional_mean, unconditional_basis, unconditional_values),
        )
        if not torch.isfinite(full_heun_by_weight).all():
            raise FloatingPointError(
                f"non-finite exact Heun prediction for class {class_idx}, rows {start}:{stop}"
            )
        initial_centered = noise.mul(sigma_max).sub(conditional_mean.unsqueeze(0))
        initial_coefficients = initial_centered @ conditional_basis

        for weight_index, (weight, actual_array) in enumerate(zip(weights, actual_arrays, strict=True)):
            actual = torch.from_numpy(
                np.asarray(actual_array[start:stop], dtype=np.float32)
            ).to(device).reshape(stop - start, -1)
            if not torch.isfinite(actual).all():
                raise ValueError(
                    f"non-finite CFG image for class {class_idx}, weight {weight:g}, rows {start}:{stop}"
                )
            actual_masks = [ris_mask(actual, alpha) for alpha in args.ris_thresholds]
            for threshold_index, mask in enumerate(actual_masks):
                actual_count[weight_index, threshold_index, start:stop] = (
                    mask.sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
                )

            analytic_coefficients = (
                initial_coefficients * analytic_gain_device[weight_index].unsqueeze(0)
                + analytic_shift_device[weight_index].mul(delta_device).unsqueeze(0)
            )
            full_analytic = analytic_coefficients @ conditional_basis.T
            full_analytic.add_(conditional_mean.unsqueeze(0))
            update_overlap_counts(
                actual_masks,
                full_analytic,
                list(args.ris_thresholds),
                weight_index,
                method_index["full_analytic_ode"],
                start,
                stop,
                predicted_count,
                intersection_count,
                union_count,
            )
            del full_analytic

            update_overlap_counts(
                actual_masks,
                full_heun_by_weight[weight_index],
                list(args.ris_thresholds),
                weight_index,
                method_index["full_linear_cfg_heun"],
                start,
                stop,
                predicted_count,
                intersection_count,
                union_count,
            )

            for top_k in TOP_K_VALUES:
                top_prediction = (
                    analytic_coefficients[:, :top_k] @ top_basis[:, :top_k].T
                )
                top_prediction.add_(conditional_mean.unsqueeze(0))
                for offset in THRESHOLD_OFFSETS:
                    suffix = (
                        "same"
                        if offset == 0
                        else f"minus_{abs(offset):.1f}".replace(".", "p")
                    )
                    update_overlap_counts(
                        actual_masks,
                        top_prediction,
                        [alpha + offset for alpha in args.ris_thresholds],
                        weight_index,
                        method_index[f"analytic_top{top_k}_{suffix}"],
                        start,
                        stop,
                        predicted_count,
                        intersection_count,
                        union_count,
                    )
                del top_prediction
            del analytic_coefficients, actual, actual_masks
        del noise, full_heun_by_weight, initial_centered, initial_coefficients
        if stop == n_samples or stop % max(args.batch_size * 10, 1) == 0:
            print(
                f"[class {class_idx:03d}] {stop}/{n_samples} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )

    output_path = args.results_root / "raw" / f"class_{class_idx:03d}.npz"
    atomic_savez(
        output_path,
        schema_version=np.asarray(1, dtype=np.int16),
        class_idx=np.asarray(class_idx, dtype=np.int32),
        weights=np.asarray(weights, dtype=np.float64),
        formula_gamma=gammas,
        seeds=seeds,
        ris_thresholds=np.asarray(args.ris_thresholds, dtype=np.float64),
        coverage_thresholds=np.asarray(COVERAGE_THRESHOLDS, dtype=np.float64),
        method_ids=np.asarray(METHOD_IDS),
        actual_count=actual_count,
        predicted_count=predicted_count,
        intersection_count=intersection_count,
        union_count=union_count,
        lambda_c=lambda_c,
        lambda_uc_projected=lambda_uc,
        delta_pc=delta_pc,
        analytic_gain=analytic_gain,
        analytic_shift=analytic_shift,
        sigma_schedule=schedule,
    )
    summary = {
        "class_idx": class_idx,
        "weights": weights,
        "formula_gamma": gammas,
        "n_samples": n_samples,
        "seed_start": int(seeds[0]),
        "seed_end": int(seeds[-1]),
        "ris_thresholds": args.ris_thresholds,
        "coverage_thresholds": COVERAGE_THRESHOLDS,
        "cpc_parameter_source": cpc_source,
        "cpc_assumption": "The analytic ODE reduces Sigma_uc to diag(U_c^T Sigma_uc U_c) in the conditional basis",
        "guidance_mapping": "D_uc + w(D_c-D_uc) = D_c + (w-1)(D_c-D_uc)",
        "analytic_solution": "exact homogeneous factor from Theorem 1; non-homogeneous integral evaluated by log-sigma RK4",
        "heun_solution": "full conditional and unconditional linear denoisers evaluated in their own eigenbases at every EDM Heun evaluation",
        "ode_integration_steps": args.ode_integration_steps,
        "sampler": {
            "num_steps": num_steps,
            "sigma_min": sigma_min,
            "sigma_max": sigma_max,
            "rho": rho,
        },
        "actual_mean_coverage": {
            format_weight(weight): {
                f"{alpha:.2f}": float(
                    actual_count[weight_index, threshold_index].mean()
                    / (IMAGE_SHAPE[1] * IMAGE_SHAPE[2])
                )
                for threshold_index, alpha in enumerate(args.ris_thresholds)
            }
            for weight_index, weight in enumerate(weights)
        },
        "weight_metadata": weight_metadata,
        "output": output_path,
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json(
        args.results_root / "summaries" / f"class_{class_idx:03d}.json", summary
    )
    del (
        actual_arrays,
        covariance_payload,
        conditional_basis,
        conditional_values,
        conditional_mean,
        conditional_mean_cpu,
        analytic_gain_device,
        analytic_shift_device,
        delta_device,
        top_basis,
        weights_device,
        schedule_device,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_CFG_RESULTS_ROOT)
    parser.add_argument("--equation-cache-root", type=Path, default=DEFAULT_EQUATION_CACHE_ROOT)
    parser.add_argument("--mean-shift-cache-root", type=Path, default=DEFAULT_MEAN_SHIFT_CACHE_ROOT)
    parser.add_argument("--classes", type=int, nargs="+")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--operator-block", type=int, default=128)
    parser.add_argument("--ode-integration-steps", type=int, default=2048)
    parser.add_argument("--ris-thresholds", type=parse_float_list, default=RIS_THRESHOLDS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.results_root = args.results_root.resolve()
    args.equation_cache_root = args.equation_cache_root.resolve()
    args.mean_shift_cache_root = args.mean_shift_cache_root.resolve()
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("shard-id must satisfy 0 <= shard-id < num-shards")
    if args.batch_size < 1 or args.operator_block < 1 or args.ode_integration_steps < 128:
        raise ValueError("batch-size and operator-block must be positive; ODE steps must be >= 128")
    discovered = discover_class_weights(args.data_root)
    all_classes = sorted(discovered) if args.classes is None else sorted(set(args.classes))
    missing = sorted(set(all_classes) - set(discovered))
    if missing:
        raise FileNotFoundError(f"classes lack a complete supported CFG weight panel: {missing}")
    if len(discovered) != 57:
        raise ValueError(f"expected 57 CFG classes and found {len(discovered)}")
    classes = all_classes[args.shard_id :: args.num_shards]
    device = resolve_device(args.device)
    args.results_root.mkdir(parents=True, exist_ok=True)

    unconditional_mean_cpu = load_mean(args.data_root / "uncond" / "mean.pt")
    unconditional_basis, unconditional_values, unconditional_payload = load_svd(
        args.data_root / "uncond" / "covariance.pt", device
    )
    unconditional_mean = unconditional_mean_cpu.to(device)
    atomic_json(
        args.results_root / "analysis_config.json",
        {
            "schema_version": 1,
            "data_root": args.data_root,
            "all_classes": all_classes,
            "class_weights": discovered,
            "ris_thresholds": args.ris_thresholds,
            "coverage_thresholds": COVERAGE_THRESHOLDS,
            "predictors": PREDICTOR_SPECS,
            "stored_guidance": "D_uc + w(D_c-D_uc)",
            "paper_guidance": "D_c + gamma(D_c-D_uc)",
            "formula_gamma": "w-1",
            "cpc_assumption": "analytic ODE only: lambda_uc,k = u_c,k^T Sigma_uc u_c,k",
            "heun_predictor": "full non-commuting conditional and unconditional linear denoisers",
            "metric_aggregation": [
                "pixel-pooled micro within actual-coverage cohorts",
                "mean of per-sample ratios over nonzero metric denominators",
            ],
        },
    )
    print(
        f"[setup] device={device} shard={args.shard_id}/{args.num_shards} "
        f"classes={classes}",
        flush=True,
    )
    for class_idx in classes:
        raw_path = args.results_root / "raw" / f"class_{class_idx:03d}.npz"
        summary_path = args.results_root / "summaries" / f"class_{class_idx:03d}.json"
        if raw_path.is_file() and summary_path.is_file() and not args.overwrite:
            print(f"[class {class_idx:03d}] complete, skipping", flush=True)
            continue
        summary = analyze_class(
            class_idx,
            discovered[class_idx],
            args,
            device,
            unconditional_basis,
            unconditional_values,
            unconditional_mean,
        )
        print(
            f"[class {class_idx:03d}] done n={summary['n_samples']} "
            f"elapsed={summary['elapsed_seconds']:.1f}s",
            flush=True,
        )
    del unconditional_payload, unconditional_basis, unconditional_values, unconditional_mean
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
