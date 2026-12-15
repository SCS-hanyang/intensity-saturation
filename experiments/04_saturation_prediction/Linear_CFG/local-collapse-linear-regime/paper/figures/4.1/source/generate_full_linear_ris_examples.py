#!/usr/bin/env python3
"""Render RIS regions predicted by full-dimensional linear-Heun samples."""

from __future__ import annotations

import gc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


FIGURE_DIR = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.1/source/generate_full_linear_ris_examples.py').parent
DATA_ROOT = FIGURE_DIR / "sample_data"
COEFFICIENT_ROOT = FIGURE_DIR / "edm/eigenvectors_linearity/results/per_class"
INDIVIDUAL_DIR = FIGURE_DIR / "Figure_2_개별" / "full_linear_ris_examples"

IMAGE_SHAPE = (3, 64, 64)
NUM_STEPS = 32
SIGMA_MIN = 0.002
SIGMA_MAX = 80.0
RHO = 7.0
RIS_THRESHOLD = 0.95
MASK_COLOR = "#D62728"

# Fixed before evaluating the full-linear masks. The set includes three samples
# with white RIS and three with black RIS in the trained-model output.
EXAMPLES = (
    (429, 7919),
    (392, 6642),
    (508, 3027),
    (31, 8774),
    (504, 1264),
    (0, 145),
)


def sigma_schedule() -> torch.Tensor:
    step = torch.arange(NUM_STEPS, dtype=torch.float64)
    schedule = (
        SIGMA_MAX ** (1.0 / RHO)
        + step
        / (NUM_STEPS - 1)
        * (SIGMA_MIN ** (1.0 / RHO) - SIGMA_MAX ** (1.0 / RHO))
    ) ** RHO
    return torch.cat((schedule, torch.zeros_like(schedule[:1])))


def linear_heun_gain(eigenvalues: torch.Tensor) -> torch.Tensor:
    """Return the exact 32-step Heun gain for every covariance mode."""
    schedule = sigma_schedule()
    eigenvalues = eigenvalues.to(torch.float64)
    gain = torch.ones_like(eigenvalues)
    for step_idx in range(NUM_STEPS):
        sigma_cur = schedule[step_idx]
        sigma_next = schedule[step_idx + 1]
        derivative_cur = sigma_cur / (eigenvalues + sigma_cur.square()) * gain
        predicted = gain + (sigma_next - sigma_cur) * derivative_cur
        if step_idx < NUM_STEPS - 1:
            derivative_next = (
                sigma_next / (eigenvalues + sigma_next.square()) * predicted
            )
            predicted = gain + (sigma_next - sigma_cur) * 0.5 * (
                derivative_cur + derivative_next
            )
        gain = predicted
    return gain


def initial_noise(seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(IMAGE_SHAPE, generator=generator).reshape(-1)


def full_linear_sample(class_idx: int, seed: int) -> tuple[np.ndarray, float]:
    class_dir = DATA_ROOT / f"class_{class_idx}"
    mean = torch.load(
        class_dir / "mean.pt", map_location="cpu", weights_only=True
    ).reshape(-1)
    svd = torch.load(
        class_dir / "covariance.pt",
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    if not isinstance(svd, (tuple, list)) or len(svd) < 2:
        raise TypeError(f"Unexpected SVD payload for class {class_idx}")
    eigenvectors = svd[0]
    eigenvalues = svd[1].reshape(-1)
    if eigenvectors.shape != (int(np.prod(IMAGE_SHAPE)),) * 2:
        raise ValueError(f"Unexpected eigenvector shape: {eigenvectors.shape}")

    dtype = eigenvectors.dtype
    centered_initial = (
        initial_noise(seed).to(dtype=dtype) * SIGMA_MAX - mean.to(dtype=dtype)
    )
    coefficients = eigenvectors.T @ centered_initial
    gains = linear_heun_gain(eigenvalues).to(dtype=dtype)
    final_coefficients = gains * coefficients
    result = mean.to(dtype=dtype) + eigenvectors @ final_coefficients
    image = result.reshape(IMAGE_SHAPE).to(torch.float32).numpy()

    saved = np.load(COEFFICIENT_ROOT / f"class_{class_idx:03d}_coeffs.npz")
    reference = np.asarray(saved["coeff_pred"][seed], dtype=np.float32)
    reconstructed = final_coefficients[: reference.size].to(torch.float32).numpy()
    coefficient_max_error = float(np.max(np.abs(reconstructed - reference)))
    np.testing.assert_allclose(reconstructed, reference, rtol=2e-5, atol=2e-4)

    del svd, eigenvectors, eigenvalues, mean, centered_initial, coefficients, gains
    del final_coefficients, result
    gc.collect()
    return image, coefficient_max_error


def trained_model_sample(class_idx: int, seed: int) -> np.ndarray:
    path = (
        DATA_ROOT
        / f"class_{class_idx}"
        / "cfg_samples"
        / "cfg"
        / "w1"
        / "final.npy"
    )
    return np.asarray(np.load(path, mmap_mode="r")[seed], dtype=np.float32)


def ris_mask(image: np.ndarray) -> np.ndarray:
    white = np.all(image >= RIS_THRESHOLD, axis=0)
    black = np.all(image <= -RIS_THRESHOLD, axis=0)
    return white | black


def display_image(image: np.ndarray) -> np.ndarray:
    return np.clip(np.moveaxis((image + 1.0) * 0.5, 0, -1), 0.0, 1.0)


def overlay_mask(axis: plt.Axes, image: np.ndarray, mask: np.ndarray) -> None:
    axis.imshow(display_image(image), interpolation="nearest")
    red = np.zeros((*mask.shape, 4), dtype=np.float32)
    red[..., :3] = np.array([0.839, 0.153, 0.157], dtype=np.float32)
    red[..., 3] = mask.astype(np.float32) * 0.62
    axis.imshow(red, interpolation="nearest")


def clean_axis(axis: plt.Axes) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def save_individual(
    class_idx: int, seed: int, original: np.ndarray, predicted_mask: np.ndarray
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(3.18, 1.56))
    axes[0].imshow(display_image(original), interpolation="nearest")
    overlay_mask(axes[1], original, predicted_mask)
    for axis in axes:
        clean_axis(axis)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.035)
    stem = INDIVIDUAL_DIR / f"class_{class_idx:03d}_seed_{seed:04d}"
    figure.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0)
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0)
    plt.close(figure)


def main() -> None:
    INDIVIDUAL_DIR.mkdir(parents=True, exist_ok=True)
    rendered: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for class_idx, seed in EXAMPLES:
        print(f"Computing class {class_idx}, seed {seed}", flush=True)
        original = trained_model_sample(class_idx, seed)
        linear_output, coefficient_max_error = full_linear_sample(class_idx, seed)
        predicted_mask = ris_mask(linear_output)
        rendered.append((class_idx, seed, original, predicted_mask))
        save_individual(class_idx, seed, original, predicted_mask)
        print(
            f"  predicted RIS coverage={100.0 * predicted_mask.mean():.2f}%, "
            f"top-50 coefficient max error={coefficient_max_error:.3e}",
            flush=True,
        )

    figure, axes = plt.subplots(3, 4, figsize=(7.05, 5.26))
    for sample_idx, (_, _, original, predicted_mask) in enumerate(rendered):
        row = sample_idx // 2
        column = 2 * (sample_idx % 2)
        axes[row, column].imshow(display_image(original), interpolation="nearest")
        overlay_mask(axes[row, column + 1], original, predicted_mask)

    for axis in axes.flat:
        clean_axis(axis)
    axes[0, 0].set_title("Generated sample", fontsize=8.2, pad=3)
    axes[0, 1].set_title("Predicted RIS", fontsize=8.2, pad=3)
    axes[0, 2].set_title("Generated sample", fontsize=8.2, pad=3)
    axes[0, 3].set_title("Predicted RIS", fontsize=8.2, pad=3)
    figure.subplots_adjust(
        left=0.005, right=0.995, bottom=0.005, top=0.955, wspace=0.035, hspace=0.055
    )
    stem = FIGURE_DIR / "full_linear_denoiser_ris_examples"
    figure.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.01)
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)


if __name__ == "__main__":
    main()
