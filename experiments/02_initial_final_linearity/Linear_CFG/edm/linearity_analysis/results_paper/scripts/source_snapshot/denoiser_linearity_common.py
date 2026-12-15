#!/usr/bin/env python3
"""Numerical definitions for paper-style denoiser linearity measurements."""

from __future__ import annotations

from typing import Dict

import numpy as np


EPS = 1e-12


def projected_linearity_metrics(
    mixed_coeff: np.ndarray,
    linear_combo_coeff: np.ndarray,
    full_pair_cosine: np.ndarray,
    full_pair_nmse: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Measure Eq. (11)/(12) after projection onto each eigenvector.

    A one-dimensional cosine for one pair reduces to a sign comparison. To
    retain a continuous rank-wise analogue of Eq. (11), the pair dimension is
    treated as the vector dimension. The literal scalar analogue is retained
    as ``projected_sign_ls``. The full-image per-pair Eq. (11) score is stored
    as ``full_cosine``.
    """
    target = np.asarray(mixed_coeff, dtype=np.float64)
    predicted = np.asarray(linear_combo_coeff, dtype=np.float64)
    full_cosine = np.asarray(full_pair_cosine, dtype=np.float64)
    full_nmse = np.asarray(full_pair_nmse, dtype=np.float64)
    if target.shape != predicted.shape or target.ndim != 3:
        raise ValueError(f"projected arrays must share [pair, step, rank], got {target.shape}")
    if full_cosine.shape != target.shape[:2] or full_nmse.shape != target.shape[:2]:
        raise ValueError("full-image pair metrics must have shape [pair, step]")
    if target.shape[0] < 2:
        raise ValueError("at least two pairs are required")

    residual = predicted - target
    target_energy = np.sum(target**2, axis=0)
    predicted_energy = np.sum(predicted**2, axis=0)
    dot = np.sum(target * predicted, axis=0)
    cosine = dot / np.maximum(np.sqrt(target_energy * predicted_energy), EPS)
    nmse = np.sum(residual**2, axis=0) / np.maximum(target_energy, EPS)

    target_centered = target - target.mean(axis=0, keepdims=True)
    predicted_centered = predicted - predicted.mean(axis=0, keepdims=True)
    centered_dot = np.sum(target_centered * predicted_centered, axis=0)
    centered_norm = np.sqrt(
        np.sum(target_centered**2, axis=0) * np.sum(predicted_centered**2, axis=0)
    )
    pearson = centered_dot / np.maximum(centered_norm, EPS)
    predicted_variance = np.mean(predicted_centered**2, axis=0)
    covariance = np.mean(predicted_centered * target_centered, axis=0)
    slope = covariance / np.maximum(predicted_variance, EPS)
    rms_target = np.sqrt(np.mean(target**2, axis=0))
    bias_over_rms = residual.mean(axis=0) / np.maximum(rms_target, EPS)

    return {
        "projected_cosine": np.clip(cosine, -1.0, 1.0),
        "projected_nmse": nmse,
        "projected_nrmse": np.sqrt(np.maximum(nmse, 0.0)),
        "projected_sign_ls": np.mean(
            np.signbit(target) == np.signbit(predicted), axis=0
        ),
        "projected_pearson_r2": np.clip(pearson, -1.0, 1.0) ** 2,
        "projected_slope_predicted_to_mixed": slope,
        "projected_bias_over_rms": bias_over_rms,
        "full_cosine": full_cosine.mean(axis=0),
        "full_cosine_standard_error": full_cosine.std(axis=0, ddof=1)
        / np.sqrt(full_cosine.shape[0]),
        "full_nmse": full_nmse.mean(axis=0),
        "full_nrmse": np.sqrt(np.maximum(full_nmse.mean(axis=0), 0.0)),
    }


def self_test() -> None:
    rng = np.random.default_rng(20260826)
    target = rng.normal(size=(32, 5, 3))
    full_cosine = np.ones((32, 5), dtype=np.float64)
    full_nmse = np.zeros((32, 5), dtype=np.float64)
    exact = projected_linearity_metrics(target, target.copy(), full_cosine, full_nmse)
    np.testing.assert_allclose(exact["projected_cosine"], 1.0, atol=1e-12)
    np.testing.assert_allclose(exact["projected_nmse"], 0.0, atol=1e-12)
    np.testing.assert_allclose(exact["projected_sign_ls"], 1.0, atol=1e-12)
    np.testing.assert_allclose(exact["full_cosine"], 1.0, atol=1e-12)

    scaled = projected_linearity_metrics(target, 2.0 * target, full_cosine, full_nmse)
    np.testing.assert_allclose(scaled["projected_cosine"], 1.0, atol=1e-12)
    np.testing.assert_allclose(scaled["projected_nmse"], 1.0, atol=1e-12)
    np.testing.assert_allclose(
        scaled["projected_slope_predicted_to_mixed"], 0.5, atol=1e-12
    )


if __name__ == "__main__":
    self_test()
    print("denoiser linearity numerical self-tests passed")
