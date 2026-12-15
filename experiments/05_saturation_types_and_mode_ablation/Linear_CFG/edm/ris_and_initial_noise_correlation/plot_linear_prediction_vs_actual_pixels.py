#!/usr/bin/env python3
"""Scatter full-linear predicted pixels against paired generated-image pixels."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_linear_prediction_vs_actual_pixels.py').parent
DEFAULT_RAW = (
    SCRIPT_DIR
    / "results"
    / "cfg_ris"
    / "cfg_weight_sweep_examples"
    / "full_linear_cfg_saturation_predictions.npz"
)
DEFAULT_OUTPUT_STEM = (
    SCRIPT_DIR
    / "results"
    / "figures"
    / "linear_prediction_vs_actual_pixels_w2"
)


def load_pairs(path: Path) -> tuple[np.ndarray, np.ndarray, int, float]:
    with np.load(path) as data:
        predicted = data["linear_cfg_predictions"].astype(np.float32)
        actual = data["original_images"].astype(np.float32)
        weight = float(data["weight"])
    if predicted.shape != actual.shape or predicted.ndim != 4:
        raise ValueError(
            f"expected paired (N,C,H,W) arrays, got {predicted.shape} and {actual.shape}"
        )
    if not np.isfinite(predicted).all() or not np.isfinite(actual).all():
        raise ValueError("prediction and actual arrays must be finite")
    return predicted.reshape(-1), actual.reshape(-1), predicted.shape[0], weight


def deterministic_subsample(
    predicted: np.ndarray,
    actual: np.ndarray,
    max_points: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if predicted.size <= max_points:
        return predicted, actual
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(predicted.size, size=max_points, replace=False))
    return predicted[selected], actual[selected]


def plot_scatter(
    predicted: np.ndarray,
    actual: np.ndarray,
    n_images: int,
    weight: float,
    output_stem: Path,
    max_points: int,
    seed: int,
) -> None:
    x, y = deterministic_subsample(predicted, actual, max_points, seed)
    correlation = float(np.corrcoef(predicted, actual)[0, 1])
    overall_mae = float(np.mean(np.abs(actual - predicted)))

    center = np.abs(predicted) < 0.25
    boundary = (np.abs(predicted) >= 0.90) & (np.abs(predicted) <= 1.10)
    center_mae = float(np.mean(np.abs(actual[center] - predicted[center])))
    boundary_mae = float(np.mean(np.abs(actual[boundary] - predicted[boundary])))

    limit = max(
        1.25,
        float(np.ceil(10.0 * max(np.max(np.abs(predicted)), np.max(np.abs(actual)))) / 10.0),
    )
    figure, axis = plt.subplots(figsize=(6.4, 6.2))
    axis.scatter(
        x,
        y,
        s=1.3,
        alpha=0.035,
        color="#245f91",
        edgecolors="none",
        rasterized=True,
        label=f"paired RGB values (n={predicted.size:,})",
        zorder=2,
    )
    axis.plot(
        [-limit, limit],
        [-limit, limit],
        color="#d62728",
        linestyle="--",
        linewidth=1.4,
        label=r"$y=x$",
        zorder=4,
    )
    axis.axhline(-1.0, color="0.60", linestyle=":", linewidth=0.8, zorder=1)
    axis.axhline(1.0, color="0.60", linestyle=":", linewidth=0.8, zorder=1)
    axis.axvline(-1.0, color="0.72", linestyle=":", linewidth=0.7, zorder=1)
    axis.axvline(1.0, color="0.72", linestyle=":", linewidth=0.7, zorder=1)
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Full linear-CFG Heun prediction (pixel value)")
    axis.set_ylabel("Actual EDM-CFG sample (pixel value)")
    axis.set_title(
        "Pixel-wise linear prediction vs. actual generated image\n"
        f"{n_images} same-seed ImageNet-64 RIS-transition samples, "
        f"CFG $w={weight:g}$",
        pad=10,
    )
    axis.text(
        0.035,
        0.965,
        "\n".join(
            (
                rf"Pearson $r={correlation:.3f}$",
                rf"overall MAE $={overall_mae:.3f}$",
                rf"MAE, $|x|<0.25$: ${center_mae:.3f}$",
                rf"MAE, $0.9\leq|x|\leq1.1$: ${boundary_mae:.3f}$",
            )
        ),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "0.75",
            "alpha": 0.92,
        },
        zorder=5,
    )
    axis.legend(loc="lower right", frameon=False, fontsize=9, markerscale=5)
    axis.grid(False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=260, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(
        f"[data] images={n_images} paired_values={predicted.size:,} "
        f"plotted={x.size:,} weight={weight:g}",
        flush=True,
    )
    print(
        f"[stats] r={correlation:.6f} mae={overall_mae:.6f} "
        f"center_mae={center_mae:.6f} boundary_mae={boundary_mae:.6f}",
        flush=True,
    )
    print(f"[figure] {png_path}", flush=True)
    print(f"[figure] {pdf_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument(
        "--max-points",
        type=int,
        default=300_000,
        help="deterministic plotting subsample; summary statistics always use all pixels",
    )
    parser.add_argument("--seed", type=int, default=20260904)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_points < 1:
        raise ValueError("--max-points must be positive")
    predicted, actual, n_images, weight = load_pairs(args.raw.resolve())
    plot_scatter(
        predicted,
        actual,
        n_images,
        weight,
        args.output_stem.resolve(),
        args.max_points,
        args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
