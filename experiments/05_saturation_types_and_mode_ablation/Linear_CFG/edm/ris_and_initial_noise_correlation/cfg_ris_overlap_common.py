#!/usr/bin/env python3
"""Shared definitions for CFG initial-noise RIS-mask prediction."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

try:
    from .ris_overlap_common import IMAGE_SHAPE, SCRIPT_DIR
except ImportError:
    from ris_overlap_common import IMAGE_SHAPE, SCRIPT_DIR


DEFAULT_CFG_RESULTS_ROOT = SCRIPT_DIR / "results" / "cfg_ris_mask_prediction"

TOP_K_VALUES = (1, 3, 5)
THRESHOLD_OFFSETS = (0.0, -0.1, -0.2)

DENSE_47_WEIGHTS = (1.0, 2.0, 2.5, 3.0, 3.5, 5.0, 8.0, 10.0)
LEGACY_10_WEIGHTS = (0.0, 1.0, 3.0, 5.0, 7.0, 9.0, 10.0, 15.0)
COMMON_WEIGHTS = tuple(sorted(set(DENSE_47_WEIGHTS) & set(LEGACY_10_WEIGHTS)))
DENSE_47_ONLY_WEIGHTS = tuple(
    weight for weight in DENSE_47_WEIGHTS if weight not in COMMON_WEIGHTS
)
LEGACY_10_ONLY_WEIGHTS = tuple(
    weight for weight in LEGACY_10_WEIGHTS if weight not in COMMON_WEIGHTS
)

WEIGHT_SCOPES = (
    {
        "scope_id": "common_57",
        "label": "Common weights: 57 classes",
        "weights": COMMON_WEIGHTS,
        "expected_classes": 57,
    },
    {
        "scope_id": "dense_47",
        "label": "47-class-only weights",
        "weights": DENSE_47_ONLY_WEIGHTS,
        "expected_classes": 47,
    },
    {
        "scope_id": "legacy_10",
        "label": "10-class-only weights",
        "weights": LEGACY_10_ONLY_WEIGHTS,
        "expected_classes": 10,
    },
)


def format_weight(weight: float) -> str:
    return f"w{float(weight):g}"


def same_weight(left: float, right: float) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-9)


def weight_scope(weight: float) -> dict[str, Any]:
    matches = [
        scope
        for scope in WEIGHT_SCOPES
        if any(same_weight(weight, candidate) for candidate in scope["weights"])
    ]
    if len(matches) != 1:
        raise ValueError(f"weight {weight:g} belongs to {len(matches)} reporting scopes")
    return matches[0]


def predictor_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {
            "method_id": "full_analytic_ode",
            "label": "Full CPC analytic ODE",
            "family": "full_analytic_ode",
            "top_k": 0,
            "threshold_offset": 0.0,
        },
        {
            "method_id": "full_linear_cfg_heun",
            "label": "Full linear-CFG Heun",
            "family": "full_linear_cfg_heun",
            "top_k": 0,
            "threshold_offset": 0.0,
        },
    ]
    for top_k in TOP_K_VALUES:
        for offset in THRESHOLD_OFFSETS:
            suffix = "same" if offset == 0 else f"minus_{abs(offset):.1f}".replace(".", "p")
            threshold_label = "alpha" if offset == 0 else f"alpha-{abs(offset):.1f}"
            specs.append(
                {
                    "method_id": f"analytic_top{top_k}_{suffix}",
                    "label": f"ODE top-{top_k}, {threshold_label}",
                    "family": f"analytic_top{top_k}",
                    "top_k": top_k,
                    "threshold_offset": offset,
                }
            )
    return specs


PREDICTOR_SPECS = predictor_specs()
METHOD_IDS = tuple(str(spec["method_id"]) for spec in PREDICTOR_SPECS)


def class_weight_paths(data_root: Path, class_idx: int, weight: float) -> dict[str, Path]:
    class_dir = data_root / f"class_{class_idx}"
    sample_root = class_dir / "cfg_samples"
    weight_root = sample_root / "cfg" / format_weight(weight)
    return {
        "class_dir": class_dir,
        "mean": class_dir / "mean.pt",
        "covariance": class_dir / "covariance.pt",
        "unconditional_mean": data_root / "uncond" / "mean.pt",
        "unconditional_covariance": data_root / "uncond" / "covariance.pt",
        "config": sample_root / "config.json",
        "meta": weight_root / "meta.json",
        "final": weight_root / "final.npy",
    }


def discover_class_weights(data_root: Path) -> dict[int, tuple[float, ...]]:
    discovered: dict[int, tuple[float, ...]] = {}
    for class_dir in sorted(data_root.glob("class_*")):
        suffix = class_dir.name.removeprefix("class_")
        if not class_dir.is_dir() or not suffix.isdigit():
            continue
        class_idx = int(suffix)
        sample_root = class_dir / "cfg_samples"
        config = sample_root / "config.json"
        if not config.is_file() or not (class_dir / "mean.pt").is_file() or not (
            class_dir / "covariance.pt"
        ).is_file():
            continue
        weights: list[float] = []
        for directory in (sample_root / "cfg").glob("w*"):
            if not directory.is_dir():
                continue
            try:
                weight = float(directory.name.removeprefix("w"))
            except ValueError:
                continue
            if (directory / "final.npy").is_file() and (directory / "meta.json").is_file():
                weights.append(weight)
        pattern = tuple(sorted(weights))
        if pattern in (DENSE_47_WEIGHTS, LEGACY_10_WEIGHTS):
            discovered[class_idx] = pattern
    return dict(sorted(discovered.items()))


def expected_count_shape(n_weights: int, n_thresholds: int, n_samples: int) -> tuple[int, ...]:
    return (n_weights, n_thresholds, len(METHOD_IDS), n_samples)


def n_pixels() -> int:
    return IMAGE_SHAPE[1] * IMAGE_SHAPE[2]
