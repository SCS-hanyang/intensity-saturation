#!/usr/bin/env python3
"""Overlay full linear-CFG Sampler saturation predictions on 20 CFG images."""

from __future__ import annotations

import argparse
import csv
import gc
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from predict_cfg_ris_masks import (  # noqa: E402
    exact_linear_cfg_heun_batch,
    load_mean,
    load_svd,
)
from ris_overlap_common import (  # noqa: E402
    IMAGE_SHAPE,
    N_PIXELS,
    atomic_json,
    atomic_savez,
    build_sigma_schedule,
    load_json,
    make_initial_noise,
    resolve_device,
)


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_cfg_linear_sampler_saturation_overlay.py').parent
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_EXAMPLE_ROOT = SCRIPT_DIR / "results" / "cfg_weight_sweep_examples"
DEFAULT_SELECTION = DEFAULT_EXAMPLE_ROOT / "selected_samples.csv"
DEFAULT_FIGURE = DEFAULT_EXAMPLE_ROOT / "full_linear_cfg_saturation_overlay_20x2.png"
DEFAULT_THRESHOLD_FIGURE = (
    DEFAULT_EXAMPLE_ROOT / "full_linear_cfg_saturation_thresholds_20x4.png"
)
DEFAULT_RAW = DEFAULT_EXAMPLE_ROOT / "full_linear_cfg_saturation_predictions.npz"
DEFAULT_MANIFEST = DEFAULT_EXAMPLE_ROOT / "full_linear_cfg_saturation_overlay.json"


def load_selection(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        {
            "class_idx": int(row["class_idx"]),
            "row_index": int(row["row_index"]),
            "seed": int(row["seed"]),
        }
        for row in rows
    ]
    if len(selected) != 20 or len({row["class_idx"] for row in selected}) != 20:
        raise ValueError("selection must contain 20 distinct classes")
    return selected


def load_originals(
    selected: list[dict[str, Any]], data_root: Path, weight: float
) -> np.ndarray:
    originals: list[np.ndarray] = []
    for row in selected:
        path = (
            data_root
            / f"class_{row['class_idx']}"
            / "cfg_samples"
            / "cfg"
            / f"w{weight:g}"
            / "final.npy"
        )
        original = np.load(path, mmap_mode="r")[row["row_index"]]
        originals.append(np.asarray(original, dtype=np.float32))
    return np.stack(originals, axis=0)


@torch.inference_mode()
def predict_selected(
    selected: list[dict[str, Any]],
    data_root: Path,
    weight: float,
    device: torch.device,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    unconditional_mean_cpu = load_mean(data_root / "uncond" / "mean.pt")
    unconditional_basis, unconditional_values, unconditional_payload = load_svd(
        data_root / "uncond" / "covariance.pt", device
    )
    unconditional_mean = unconditional_mean_cpu.to(device)
    predictions: list[np.ndarray] = []
    sampler_settings: list[dict[str, Any]] = []
    started = time.perf_counter()

    for index, row in enumerate(selected, start=1):
        class_idx = row["class_idx"]
        class_root = data_root / f"class_{class_idx}"
        conditional_mean_cpu = load_mean(class_root / "mean.pt")
        conditional_basis, conditional_values, conditional_payload = load_svd(
            class_root / "covariance.pt", device
        )
        conditional_mean = conditional_mean_cpu.to(device)
        config = load_json(class_root / "cfg_samples" / "config.json")
        schedule = build_sigma_schedule(
            int(config["num_steps"]),
            float(config["sigma_min"]),
            float(config["sigma_max"]),
            float(config["rho"]),
        ).to(device=device, dtype=torch.float32)
        initial_noise = make_initial_noise([row["seed"]]).to(device)
        prediction = exact_linear_cfg_heun_batch(
            initial_noise,
            torch.tensor([weight], dtype=torch.float32, device=device),
            schedule,
            (conditional_mean, conditional_basis, conditional_values),
            (unconditional_mean, unconditional_basis, unconditional_values),
        )[0, 0]
        if not torch.isfinite(prediction).all():
            raise FloatingPointError(
                f"non-finite prediction for class {class_idx}, seed {row['seed']}"
            )
        predictions.append(
            prediction.to(device="cpu", dtype=torch.float32)
            .numpy()
            .reshape(IMAGE_SHAPE)
        )
        sampler_settings.append(
            {
                "class_idx": class_idx,
                "seed": row["seed"],
                "num_steps": int(config["num_steps"]),
                "sigma_min": float(config["sigma_min"]),
                "sigma_max": float(config["sigma_max"]),
                "rho": float(config["rho"]),
            }
        )
        del (
            conditional_mean_cpu,
            conditional_mean,
            conditional_basis,
            conditional_values,
            conditional_payload,
            initial_noise,
            prediction,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[prediction] {index:02d}/20 class={class_idx} seed={row['seed']} "
            f"elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )
    del unconditional_payload
    return np.stack(predictions, axis=0), sampler_settings


def saturation_masks(
    predictions: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    white = np.all(predictions > threshold, axis=1)
    black = np.all(predictions < -threshold, axis=1)
    if np.any(white & black):
        raise AssertionError("white and black saturation masks must be disjoint")
    return white, black


def blend_overlay(
    original_rgb: np.ndarray,
    white_mask: np.ndarray,
    black_mask: np.ndarray,
    opacity: float,
) -> np.ndarray:
    output = original_rgb.copy()
    red = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    blue = np.asarray([0.0, 0.25, 1.0], dtype=np.float32)
    output[white_mask] = (1.0 - opacity) * output[white_mask] + opacity * red
    output[black_mask] = (1.0 - opacity) * output[black_mask] + opacity * blue
    return output


def make_figure(
    selected: list[dict[str, Any]],
    originals: np.ndarray,
    white_masks: np.ndarray,
    black_masks: np.ndarray,
    threshold: float,
    opacity: float,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(
        20,
        2,
        figsize=(9.0, 35.0),
        gridspec_kw={"wspace": 0.055, "hspace": 0.075},
    )
    axes[0, 0].set_title("Original CFG sample (w=2)", fontsize=11, weight="bold")
    axes[0, 1].set_title(
        "Predicted saturation overlay", fontsize=11, weight="bold"
    )
    for index, row in enumerate(selected):
        original_rgb = np.clip(
            (originals[index].transpose(1, 2, 0) + 1.0) / 2.0, 0.0, 1.0
        )
        overlay = blend_overlay(
            original_rgb, white_masks[index], black_masks[index], opacity
        )
        axes[index, 0].imshow(original_rgb, interpolation="nearest")
        axes[index, 1].imshow(overlay, interpolation="nearest")
        for axis in axes[index]:
            axis.set_xticks([])
            axis.set_yticks([])
        actual_absolute = np.all(np.abs(originals[index]) > threshold, axis=0)
        axes[index, 0].text(
            0.98,
            0.03,
            f"Satu. Area {actual_absolute.mean() * 100:.1f}%",
            transform=axes[index, 0].transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.62, "pad": 1.6, "edgecolor": "none"},
        )
        axes[index, 1].text(
            0.98,
            0.03,
            f"red {white_masks[index].mean() * 100:.1f}% | "
            f"blue {black_masks[index].mean() * 100:.1f}%",
            transform=axes[index, 1].transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.62, "pad": 1.6, "edgecolor": "none"},
        )
        axes[index, 0].set_ylabel(
            f"class {row['class_idx']} | seed {row['seed']}",
            fontsize=8.5,
            rotation=0,
            ha="right",
            va="center",
            labelpad=72,
        )
    figure.suptitle(
        "Full linear CFG Sampler saturation prediction",
        fontsize=14,
        weight="bold",
        y=0.997,
    )
    figure.legend(
        handles=[
            Patch(facecolor="red", alpha=opacity, label=f"Predicted RGB > {threshold:.2f}"),
            Patch(facecolor=(0.0, 0.25, 1.0), alpha=opacity, label=f"Predicted RGB < -{threshold:.2f}"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.984),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    figure.subplots_adjust(left=0.20, right=0.985, top=0.970, bottom=0.008)
    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)


def make_threshold_figure(
    selected: list[dict[str, Any]],
    originals: np.ndarray,
    predictions: np.ndarray,
    thresholds: tuple[float, ...],
    opacity: float,
    output_path: Path,
) -> dict[str, dict[str, np.ndarray]]:
    masks = {
        f"{threshold:.2f}": dict(
            zip(("white", "black"), saturation_masks(predictions, threshold))
        )
        for threshold in thresholds
    }
    figure, axes = plt.subplots(
        20,
        len(thresholds) + 1,
        figsize=(4.0 * (len(thresholds) + 1), 35.0),
        gridspec_kw={"wspace": 0.045, "hspace": 0.075},
        squeeze=False,
    )
    axes[0, 0].set_title("Original CFG sample (w=2)", fontsize=11, weight="bold")
    for column, threshold in enumerate(thresholds, start=1):
        axes[0, column].set_title(
            rf"Prediction overlay ($\tau={threshold:.2f}$)",
            fontsize=11,
            weight="bold",
        )

    for index, row in enumerate(selected):
        original_rgb = np.clip(
            (originals[index].transpose(1, 2, 0) + 1.0) / 2.0, 0.0, 1.0
        )
        axes[index, 0].imshow(original_rgb, interpolation="nearest")
        actual_absolute = np.all(np.abs(originals[index]) > 0.95, axis=0)
        axes[index, 0].text(
            0.98,
            0.03,
            f"Satu. Area @ 0.95 {actual_absolute.mean() * 100:.1f}%",
            transform=axes[index, 0].transAxes,
            ha="right",
            va="bottom",
            fontsize=7.2,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.62, "pad": 1.6, "edgecolor": "none"},
        )
        axes[index, 0].set_ylabel(
            f"class {row['class_idx']} | seed {row['seed']}",
            fontsize=8.5,
            rotation=0,
            ha="right",
            va="center",
            labelpad=72,
        )
        for column, threshold in enumerate(thresholds, start=1):
            threshold_masks = masks[f"{threshold:.2f}"]
            white_mask = threshold_masks["white"][index]
            black_mask = threshold_masks["black"][index]
            overlay = blend_overlay(original_rgb, white_mask, black_mask, opacity)
            axes[index, column].imshow(overlay, interpolation="nearest")
            axes[index, column].text(
                0.98,
                0.03,
                f"red {white_mask.mean() * 100:.1f}% | "
                f"blue {black_mask.mean() * 100:.1f}%",
                transform=axes[index, column].transAxes,
                ha="right",
                va="bottom",
                fontsize=7.2,
                color="white",
                bbox={
                    "facecolor": "black",
                    "alpha": 0.62,
                    "pad": 1.6,
                    "edgecolor": "none",
                },
            )
        for axis in axes[index]:
            axis.set_xticks([])
            axis.set_yticks([])

    figure.suptitle(
        "Full linear CFG Sampler saturation prediction across thresholds",
        fontsize=14,
        weight="bold",
        y=0.997,
    )
    figure.legend(
        handles=[
            Patch(facecolor="red", alpha=opacity, label=r"All predicted RGB $>\tau$"),
            Patch(
                facecolor=(0.0, 0.25, 1.0),
                alpha=opacity,
                label=r"All predicted RGB $<-\tau$",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.984),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    figure.subplots_adjust(left=0.115, right=0.992, top=0.970, bottom=0.008)
    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)
    return masks


def parse_thresholds(value: str) -> tuple[float, ...]:
    thresholds = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not thresholds or any(not 0.0 < threshold <= 1.0 for threshold in thresholds):
        raise argparse.ArgumentTypeError(
            "thresholds must be a comma-separated list in the interval (0, 1]"
        )
    return thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument(
        "--threshold-figure", type=Path, default=DEFAULT_THRESHOLD_FIGURE
    )
    parser.add_argument("--raw-output", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--weight", type=float, default=2.0)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument(
        "--comparison-thresholds",
        type=parse_thresholds,
        default=(0.95, 0.90, 0.85),
    )
    parser.add_argument("--opacity", type=float, default=0.48)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--reuse-raw",
        action="store_true",
        help="Reuse original images and linear predictions from --raw-output",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.0 < args.opacity < 1.0:
        raise ValueError("opacity must lie between zero and one")
    device = resolve_device(args.device)
    selected = load_selection(args.selection)
    if args.reuse_raw:
        with np.load(args.raw_output) as cached:
            originals = np.asarray(cached["original_images"], dtype=np.float32)
            predictions = np.asarray(cached["linear_cfg_predictions"], dtype=np.float32)
            cached_classes = np.asarray(cached["class_indices"], dtype=np.int32)
            cached_seeds = np.asarray(cached["seeds"], dtype=np.int64)
        expected_classes = np.asarray(
            [row["class_idx"] for row in selected], dtype=np.int32
        )
        expected_seeds = np.asarray([row["seed"] for row in selected], dtype=np.int64)
        if not np.array_equal(cached_classes, expected_classes) or not np.array_equal(
            cached_seeds, expected_seeds
        ):
            raise ValueError("cached predictions do not match the selected samples")
        prior_manifest = load_json(args.manifest) if args.manifest.exists() else {}
        sampler_settings = prior_manifest.get("sampler_settings", [])
    else:
        originals = load_originals(selected, args.data_root, args.weight)
        predictions, sampler_settings = predict_selected(
            selected, args.data_root, args.weight, device
        )
    white_masks, black_masks = saturation_masks(predictions, args.threshold)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    make_figure(
        selected,
        originals,
        white_masks,
        black_masks,
        args.threshold,
        args.opacity,
        args.figure,
    )
    comparison_masks = make_threshold_figure(
        selected,
        originals,
        predictions,
        args.comparison_thresholds,
        args.opacity,
        args.threshold_figure,
    )
    if not args.reuse_raw:
        atomic_savez(
            args.raw_output,
            class_indices=np.asarray(
                [row["class_idx"] for row in selected], dtype=np.int32
            ),
            seeds=np.asarray([row["seed"] for row in selected], dtype=np.int64),
            original_images=originals,
            linear_cfg_predictions=predictions,
            predicted_white_masks=white_masks,
            predicted_black_masks=black_masks,
            threshold=np.asarray(args.threshold, dtype=np.float64),
            weight=np.asarray(args.weight, dtype=np.float64),
        )
    atomic_json(
        args.manifest,
        {
            "weight": args.weight,
            "threshold": args.threshold,
            "opacity": args.opacity,
            "selection": selected,
            "sampler": "Full linear CFG Sampler; exact conditional and unconditional covariance eigenbases; 32-step deterministic EDM Heun integration",
            "white_mask": "all three predicted RGB channels > threshold",
            "black_mask": "all three predicted RGB channels < -threshold",
            "white_pixels": white_masks.sum(axis=(1, 2)),
            "black_pixels": black_masks.sum(axis=(1, 2)),
            "comparison_thresholds": args.comparison_thresholds,
            "comparison_white_pixels": {
                threshold: values["white"].sum(axis=(1, 2))
                for threshold, values in comparison_masks.items()
            },
            "comparison_black_pixels": {
                threshold: values["black"].sum(axis=(1, 2))
                for threshold, values in comparison_masks.items()
            },
            "sampler_settings": sampler_settings,
            "figure": args.figure.resolve(),
            "threshold_figure": args.threshold_figure.resolve(),
            "raw_output": args.raw_output.resolve(),
        },
    )
    print(f"[figure] {args.figure}", flush=True)
    print(f"[threshold figure] {args.threshold_figure}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
