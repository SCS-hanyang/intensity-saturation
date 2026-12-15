#!/usr/bin/env python3
"""Shared definitions for initial-noise RIS-mask prediction experiments."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/ris_overlap_common.py').parent
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results" / "ris_mask_prediction"

IMAGE_SHAPE = (3, 64, 64)
DIMENSION = math.prod(IMAGE_SHAPE)
N_PIXELS = IMAGE_SHAPE[1] * IMAGE_SHAPE[2]
RIS_THRESHOLDS = (0.90, 0.95, 1.00)
COVERAGE_THRESHOLDS = (0.10, 0.20, 0.50)
TOP_K_VALUES = (1, 3, 5, 10)
THRESHOLD_OFFSETS = (0.0, -0.1, -0.2)
N_FOLDS = 5


def predictor_specs() -> list[dict[str, Any]]:
    """Return the ordered, stable predictor definitions used in raw files/tables."""
    specs: list[dict[str, Any]] = [
        {
            "method_id": "full_heun",
            "label": "Full linear Heun",
            "family": "full",
            "top_k": 0,
            "threshold_offset": 0.0,
        },
        {
            "method_id": "full_probability_ode",
            "label": "Full analytic ODE",
            "family": "full",
            "top_k": 0,
            "threshold_offset": 0.0,
        },
    ]
    for top_k in TOP_K_VALUES:
        for offset in THRESHOLD_OFFSETS:
            suffix = "same" if offset == 0 else f"minus_{abs(offset):.1f}".replace(".", "p")
            specs.append(
                {
                    "method_id": f"gaussian_top{top_k}_{suffix}",
                    "label": f"Gaussian top-{top_k}, alpha{offset:+.1f}",
                    "family": f"gaussian_top{top_k}",
                    "top_k": top_k,
                    "threshold_offset": offset,
                }
            )
    for top_k in TOP_K_VALUES:
        for offset in THRESHOLD_OFFSETS:
            suffix = "" if offset == 0 else f"_minus_{abs(offset):.1f}".replace(".", "p")
            specs.append(
                {
                    "method_id": f"regression_top{top_k}{suffix}",
                    "label": f"Cross-fit regression top-{top_k}, alpha{offset:+.1f}",
                    "family": f"regression_top{top_k}",
                    "top_k": top_k,
                    "threshold_offset": offset,
                }
            )
    return specs


PREDICTOR_SPECS = predictor_specs()
METHOD_IDS = tuple(str(spec["method_id"]) for spec in PREDICTOR_SPECS)


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(jsonable(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def torch_load(path: Path, *, mmap: bool = False) -> Any:
    kwargs: dict[str, Any] = {"map_location": "cpu", "weights_only": False}
    if mmap:
        kwargs["mmap"] = True
    try:
        return torch.load(path, **kwargs)
    except TypeError:
        kwargs.pop("mmap", None)
        return torch.load(path, **kwargs)


def class_paths(data_root: Path, class_idx: int) -> dict[str, Path]:
    class_dir = data_root / f"class_{class_idx}"
    sample_root = class_dir / "cfg_samples"
    weight_root = sample_root / "cfg" / "w1"
    return {
        "class_dir": class_dir,
        "mean": class_dir / "mean.pt",
        "covariance": class_dir / "covariance.pt",
        "config": sample_root / "config.json",
        "meta": weight_root / "meta.json",
        "final": weight_root / "final.npy",
    }


def discover_classes(data_root: Path) -> list[int]:
    found: list[int] = []
    for class_dir in sorted(data_root.glob("class_*")):
        suffix = class_dir.name.removeprefix("class_")
        if not class_dir.is_dir() or not suffix.isdigit():
            continue
        class_idx = int(suffix)
        paths = class_paths(data_root, class_idx)
        if all(paths[key].is_file() for key in ("mean", "covariance", "config", "meta", "final")):
            found.append(class_idx)
    return sorted(found)


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(choice)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is unavailable")
    return device


def make_initial_noise(seed_values: Sequence[int]) -> torch.Tensor:
    """Reproduce the generator's per-seed CPU float32 latent exactly."""
    values = torch.empty((len(seed_values), DIMENSION), dtype=torch.float32)
    for row, seed in enumerate(seed_values):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        values[row] = torch.randn(IMAGE_SHAPE, generator=generator).reshape(-1)
    return values


def build_sigma_schedule(
    num_steps: int, sigma_min: float, sigma_max: float, rho: float
) -> torch.Tensor:
    step = torch.arange(num_steps, dtype=torch.float64)
    schedule = (
        sigma_max ** (1.0 / rho)
        + step / (num_steps - 1)
        * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
    ) ** rho
    return torch.cat((schedule, torch.zeros_like(schedule[:1])))


def linear_heun_gain(eigenvalues: torch.Tensor, schedule: torch.Tensor) -> torch.Tensor:
    """Return the terminal multiplier of each centered PCA coordinate."""
    values = eigenvalues.to(torch.float64)
    gain = torch.ones_like(values)
    for step_idx in range(len(schedule) - 1):
        sigma_cur = schedule[step_idx]
        sigma_next = schedule[step_idx + 1]
        derivative_cur = sigma_cur / (values + sigma_cur.square()) * gain
        proposal = gain + (sigma_next - sigma_cur) * derivative_cur
        if step_idx < len(schedule) - 2:
            derivative_next = (
                sigma_next / (values + sigma_next.square()) * proposal
            )
            proposal = gain + (sigma_next - sigma_cur) * 0.5 * (
                derivative_cur + derivative_next
            )
        gain = proposal
    return gain


def probability_ode_gain(eigenvalues: torch.Tensor, sigma_t: float) -> torch.Tensor:
    values = eigenvalues.to(torch.float64).clamp_min(0.0)
    return torch.sqrt(values / (values + float(sigma_t) ** 2))


def ris_mask(flat_images: torch.Tensor, threshold: float) -> torch.Tensor:
    """Absolute RGB RIS: every channel has strict magnitude above threshold."""
    images = flat_images.reshape(-1, *IMAGE_SHAPE)
    return (images.abs() > float(threshold)).all(dim=1)


def crossfit_affine_by_mode(
    x: np.ndarray, y: np.ndarray, n_folds: int = N_FOLDS
) -> tuple[np.ndarray, np.ndarray]:
    """Fit y_i=a_i*x_i+b_i out of fold, independently for each PCA mode."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if x64.shape != y64.shape or x64.ndim != 2:
        raise ValueError("x and y must be same-shaped [sample, mode] arrays")
    if len(x64) < n_folds:
        raise ValueError("number of samples must be at least n_folds")
    predicted = np.empty_like(y64)
    coefficients = np.empty((n_folds, x64.shape[1], 2), dtype=np.float64)
    fold_ids = np.arange(len(x64), dtype=np.int64) % n_folds
    for fold in range(n_folds):
        test = fold_ids == fold
        train = ~test
        x_train = x64[train]
        y_train = y64[train]
        x_mean = x_train.mean(axis=0)
        y_mean = y_train.mean(axis=0)
        centered = x_train - x_mean
        variance = np.sum(centered * centered, axis=0)
        covariance = np.sum(centered * (y_train - y_mean), axis=0)
        slope = np.divide(
            covariance,
            variance,
            out=np.zeros_like(covariance),
            where=variance > np.finfo(np.float64).eps,
        )
        intercept = y_mean - slope * x_mean
        coefficients[fold, :, 0] = slope
        coefficients[fold, :, 1] = intercept
        predicted[test] = x64[test] * slope + intercept
    return predicted.astype(np.float32), coefficients


def safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def binary_accuracy_from_counts(
    intersection: int | float,
    union: int | float,
    total_pixels: int | float,
) -> float:
    """Return pixel accuracy from mask intersection/union sufficient statistics."""
    return safe_ratio(intersection + total_pixels - union, total_pixels)


def expected_bernoulli_accuracy(
    actual_positive: int | float,
    total_pixels: int | float,
    *,
    negative_probability: float,
) -> float:
    """Expected accuracy of an input-independent Bernoulli pixel classifier."""
    probability = float(negative_probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("negative_probability must be between zero and one")
    actual_negative = total_pixels - actual_positive
    expected_correct = probability * actual_negative + (1.0 - probability) * actual_positive
    return safe_ratio(expected_correct, total_pixels)
