#!/usr/bin/env python3
"""Shared definitions for the linear-prediction vs. Gaussian-baseline RIS experiment.

The experiment compares two predictors of the trained model's regional intensity
saturation (RIS) mask at ``alpha = 0.95`` on the 50 classes that have every CFG
weight in {1, 2, 2.5, 3, 3.5}:

* ``full_probability_ode``: full-basis analytic linear-Gaussian probability-ODE
  prediction from the paired initial noise (linearity assumption).
* ``baseline_gaussian_abs`` / ``baseline_gaussian_white``: one independent draw
  from N(mean, covariance) per sample (no linear pairing with the initial noise).
  ``abs`` marks pixels with |R|,|G|,|B| >= alpha (same definition as the actual
  mask); ``white`` marks pixels with R,G,B >= alpha literally.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linear_prediction_and_baseline/common.py').parent
RIS_DIR = SCRIPT_DIR.parent / "ris_and_initial_noise_correlation"
if str(RIS_DIR) not in sys.path:
    sys.path.insert(0, str(RIS_DIR))

from ris_overlap_common import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DIMENSION,
    IMAGE_SHAPE,
    N_PIXELS,
    atomic_json,
    atomic_savez,
    class_paths,
    jsonable,
    load_json,
    make_initial_noise,
    probability_ode_gain,
    resolve_device,
    ris_mask,
    torch_load,
)

DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
ALPHA = 0.95
REQUIRED_WEIGHTS = ("w1", "w2", "w2.5", "w3", "w3.5")
COHORT_SPECS: tuple[tuple[str, float | None, str], ...] = (
    ("all", None, "All samples"),
    ("coverage_ge10", 0.10, "Actual coverage >= 10%"),
    ("coverage_ge20", 0.20, "Actual coverage >= 20%"),
    ("coverage_ge50", 0.50, "Actual coverage >= 50%"),
)
MAIN_COHORTS = ("all", "coverage_ge10")
METHOD_SPECS = (
    {
        "method_id": "full_probability_ode",
        "label": "Full analytic ODE (linear)",
        "description": "mean + sum_i sqrt(l_i/(l_i+sigma_max^2)) <x_T-mean,u_i> u_i, mask |RGB| > alpha",
    },
    {
        "method_id": "baseline_gaussian_abs",
        "label": "Gaussian baseline, |RGB| >= alpha",
        "description": "independent draw x ~ N(mean, covariance) per sample, mask |R|,|G|,|B| >= alpha",
    },
    {
        "method_id": "baseline_gaussian_white",
        "label": "Gaussian baseline, RGB >= alpha",
        "description": "independent draw x ~ N(mean, covariance) per sample, mask R,G,B >= alpha",
    },
)
METHOD_IDS = tuple(str(spec["method_id"]) for spec in METHOD_SPECS)
BASELINE_SEED_BASE = 20_260_916


def discover_full_weight_classes(data_root: Path) -> list[int]:
    """Classes whose cfg_samples/cfg has final.npy for every required weight."""
    found: list[int] = []
    for class_dir in sorted(data_root.glob("class_*")):
        suffix = class_dir.name.removeprefix("class_")
        if not class_dir.is_dir() or not suffix.isdigit():
            continue
        class_idx = int(suffix)
        paths = class_paths(data_root, class_idx)
        # config.json / meta.json are absent for a few classes (534, 535, 555); those
        # fall back to seeds 0..N-1 and sigma_max=80 in compute_linear_and_baseline.py.
        if not all(paths[key].is_file() for key in ("mean", "covariance", "final")):
            continue
        cfg_root = class_dir / "cfg_samples" / "cfg"
        if all((cfg_root / weight / "final.npy").is_file() for weight in REQUIRED_WEIGHTS):
            found.append(class_idx)
    return sorted(found)


def white_mask(flat_images: torch.Tensor, threshold: float) -> torch.Tensor:
    images = flat_images.reshape(-1, *IMAGE_SHAPE)
    return (images >= float(threshold)).all(dim=1)


def abs_mask_inclusive(flat_images: torch.Tensor, threshold: float) -> torch.Tensor:
    images = flat_images.reshape(-1, *IMAGE_SHAPE)
    return (images.abs() >= float(threshold)).all(dim=1)


__all__ = [
    "ALPHA", "BASELINE_SEED_BASE", "COHORT_SPECS", "DEFAULT_DATA_ROOT",
    "DEFAULT_RESULTS_ROOT", "DIMENSION", "IMAGE_SHAPE", "MAIN_COHORTS",
    "METHOD_IDS", "METHOD_SPECS", "N_PIXELS", "REQUIRED_WEIGHTS", "abs_mask_inclusive",
    "atomic_json", "atomic_savez", "class_paths", "discover_full_weight_classes",
    "jsonable", "load_json", "make_initial_noise", "probability_ode_gain",
    "resolve_device", "ris_mask", "torch_load", "white_mask",
]
