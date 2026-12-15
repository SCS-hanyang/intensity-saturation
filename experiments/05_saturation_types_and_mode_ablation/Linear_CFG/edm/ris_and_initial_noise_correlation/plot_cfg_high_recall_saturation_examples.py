#!/usr/bin/env python3
"""Plot the highest-recall RIS-transition samples for three mask thresholds."""

from __future__ import annotations

import argparse
import csv
import gc
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from plot_cfg_linear_sampler_saturation_overlay import (  # noqa: E402
    blend_overlay,
    saturation_masks,
)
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


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_cfg_high_recall_saturation_examples.py').parent
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_RAW_ROOT = SCRIPT_DIR / "results" / "cfg_ris_mask_prediction" / "raw"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "results" / "cfg_weight_sweep_examples"
DEFAULT_SELECTION = DEFAULT_OUTPUT_ROOT / "high_recall_transition_samples.csv"
DEFAULT_RAW_OUTPUT = DEFAULT_OUTPUT_ROOT / "high_recall_transition_predictions.npz"
DEFAULT_MANIFEST = DEFAULT_OUTPUT_ROOT / "high_recall_transition_overlay.json"


def locate_index(values: np.ndarray, target: float, label: str) -> int:
    matches = np.flatnonzero(np.isclose(values.astype(np.float64), target))
    if len(matches) != 1:
        raise ValueError(f"expected one {label}={target:g}, found {len(matches)}")
    return int(matches[0])


def select_high_recall_samples(
    raw_root: Path,
    n_examples: int,
    selection_threshold: float,
    minimum_cfg_coverage: float,
    no_guidance_weight: float,
    cfg_weight: float,
    class_selection: str,
) -> tuple[list[dict[str, Any]], int, int]:
    minimum_pixels = math.ceil(minimum_cfg_coverage * N_PIXELS)
    candidates: list[dict[str, Any]] = []
    for path in sorted(raw_root.glob("class_*.npz")):
        with np.load(path) as source:
            weights = source["weights"]
            thresholds = source["ris_thresholds"]
            methods = source["method_ids"]
            if not (
                np.any(np.isclose(weights, no_guidance_weight))
                and np.any(np.isclose(weights, cfg_weight))
                and np.any(np.isclose(thresholds, selection_threshold))
                and np.any(methods == "full_linear_cfg_heun")
            ):
                continue
            no_guidance_index = locate_index(
                weights, no_guidance_weight, "no-guidance weight"
            )
            cfg_index = locate_index(weights, cfg_weight, "CFG weight")
            threshold_index = locate_index(
                thresholds, selection_threshold, "RIS threshold"
            )
            method_index = int(
                np.flatnonzero(methods == "full_linear_cfg_heun")[0]
            )
            actual_count = source["actual_count"]
            predicted_count = source["predicted_count"]
            intersection_count = source["intersection_count"]
            union_count = source["union_count"]
            row_indices = np.flatnonzero(
                (actual_count[no_guidance_index, threshold_index] == 0)
                & (actual_count[cfg_index, threshold_index] >= minimum_pixels)
            )
            for row_index in row_indices:
                actual_pixels = int(
                    actual_count[cfg_index, threshold_index, row_index]
                )
                predicted_pixels = int(
                    predicted_count[
                        cfg_index, threshold_index, method_index, row_index
                    ]
                )
                intersection_pixels = int(
                    intersection_count[
                        cfg_index, threshold_index, method_index, row_index
                    ]
                )
                union_pixels = int(
                    union_count[cfg_index, threshold_index, method_index, row_index]
                )
                candidates.append(
                    {
                        "class_idx": int(source["class_idx"]),
                        "row_index": int(row_index),
                        "seed": int(source["seeds"][row_index]),
                        "no_guidance_actual_pixels_at_0p95": int(
                            actual_count[
                                no_guidance_index, threshold_index, row_index
                            ]
                        ),
                        "cfg_actual_pixels_at_0p95": actual_pixels,
                        "predicted_pixels_at_0p95": predicted_pixels,
                        "intersection_pixels_at_0p95": intersection_pixels,
                        "union_pixels_at_0p95": union_pixels,
                        "recall_at_0p95": intersection_pixels / actual_pixels,
                        "precision_at_0p95": (
                            intersection_pixels / predicted_pixels
                            if predicted_pixels
                            else 0.0
                        ),
                        "iou_at_0p95": (
                            intersection_pixels / union_pixels if union_pixels else 0.0
                        ),
                    }
                )
    candidates.sort(
        key=lambda row: (
            -row["recall_at_0p95"],
            -row["precision_at_0p95"],
            -row["cfg_actual_pixels_at_0p95"],
            row["class_idx"],
            row["seed"],
        )
    )
    eligible_class_count = len({row["class_idx"] for row in candidates})
    if class_selection == "distinct":
        selected = []
        selected_classes: set[int] = set()
        for row in candidates:
            if row["class_idx"] in selected_classes:
                continue
            selected.append(row)
            selected_classes.add(row["class_idx"])
            if len(selected) == n_examples:
                break
    else:
        selected = candidates[:n_examples]
    if len(selected) != n_examples:
        raise ValueError(
            f"requested {n_examples} samples and found {len(selected)} candidates"
        )
    for rank, row in enumerate(selected, start=1):
        row["rank"] = rank
    return selected, len(candidates), eligible_class_count


def save_selection(path: Path, selected: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank",
        "class_idx",
        "row_index",
        "seed",
        "no_guidance_actual_pixels_at_0p95",
        "cfg_actual_pixels_at_0p95",
        "predicted_pixels_at_0p95",
        "intersection_pixels_at_0p95",
        "union_pixels_at_0p95",
        "recall_at_0p95",
        "precision_at_0p95",
        "iou_at_0p95",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)


def load_images(
    selected: list[dict[str, Any]], data_root: Path, weight: float
) -> np.ndarray:
    output = np.empty((len(selected), *IMAGE_SHAPE), dtype=np.float32)
    positions_by_class: dict[int, list[int]] = defaultdict(list)
    for position, row in enumerate(selected):
        positions_by_class[int(row["class_idx"])].append(position)
    for class_idx, positions in positions_by_class.items():
        path = (
            data_root
            / f"class_{class_idx}"
            / "cfg_samples"
            / "cfg"
            / f"w{weight:g}"
            / "final.npy"
        )
        images = np.load(path, mmap_mode="r")
        for position in positions:
            output[position] = np.asarray(
                images[int(selected[position]["row_index"])], dtype=np.float32
            )
        del images
    return output


@torch.inference_mode()
def predict_samples(
    selected: list[dict[str, Any]],
    data_root: Path,
    cfg_weight: float,
    device: torch.device,
) -> np.ndarray:
    unconditional_mean_cpu = load_mean(data_root / "uncond" / "mean.pt")
    unconditional_basis, unconditional_values, unconditional_payload = load_svd(
        data_root / "uncond" / "covariance.pt", device
    )
    unconditional_mean = unconditional_mean_cpu.to(device)
    output = np.empty((len(selected), *IMAGE_SHAPE), dtype=np.float32)
    positions_by_class: dict[int, list[int]] = defaultdict(list)
    for position, row in enumerate(selected):
        positions_by_class[int(row["class_idx"])].append(position)

    for class_idx, positions in positions_by_class.items():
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
        seeds = [int(selected[position]["seed"]) for position in positions]
        initial_noise = make_initial_noise(seeds).to(device)
        predictions = exact_linear_cfg_heun_batch(
            initial_noise,
            torch.tensor([cfg_weight], dtype=torch.float32, device=device),
            schedule,
            (conditional_mean, conditional_basis, conditional_values),
            (unconditional_mean, unconditional_basis, unconditional_values),
        )[0]
        if not torch.isfinite(predictions).all():
            raise FloatingPointError(f"non-finite prediction for class {class_idx}")
        predictions_cpu = predictions.to(device="cpu", dtype=torch.float32).numpy()
        for batch_index, position in enumerate(positions):
            output[position] = predictions_cpu[batch_index].reshape(IMAGE_SHAPE)
        print(
            f"[prediction] class={class_idx} samples={len(positions)}",
            flush=True,
        )
        del (
            conditional_mean_cpu,
            conditional_mean,
            conditional_basis,
            conditional_values,
            conditional_payload,
            initial_noise,
            predictions,
            predictions_cpu,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    del unconditional_payload
    return output


def absolute_mask(images: np.ndarray, threshold: float) -> np.ndarray:
    return np.all(np.abs(images) > threshold, axis=1)


def validate_selection_counts(
    selected: list[dict[str, Any]],
    no_guidance_images: np.ndarray,
    cfg_images: np.ndarray,
    predictions: np.ndarray,
    threshold: float,
) -> None:
    no_guidance_masks = absolute_mask(no_guidance_images, threshold)
    cfg_masks = absolute_mask(cfg_images, threshold)
    predicted_masks = absolute_mask(predictions, threshold)
    for index, row in enumerate(selected):
        actual_count = int(cfg_masks[index].sum())
        predicted_count = int(predicted_masks[index].sum())
        intersection_count = int((cfg_masks[index] & predicted_masks[index]).sum())
        if int(no_guidance_masks[index].sum()) != row[
            "no_guidance_actual_pixels_at_0p95"
        ]:
            raise AssertionError(f"no-guidance count mismatch at rank {row['rank']}")
        if actual_count != row["cfg_actual_pixels_at_0p95"]:
            raise AssertionError(f"CFG count mismatch at rank {row['rank']}")
        if predicted_count != row["predicted_pixels_at_0p95"]:
            raise AssertionError(f"prediction count mismatch at rank {row['rank']}")
        if intersection_count != row["intersection_pixels_at_0p95"]:
            raise AssertionError(f"intersection mismatch at rank {row['rank']}")


def image_rgb(image: np.ndarray) -> np.ndarray:
    return np.clip((image.transpose(1, 2, 0) + 1.0) / 2.0, 0.0, 1.0)


def blend_signed_overlay(
    original_rgb: np.ndarray,
    white_mask: np.ndarray,
    black_mask: np.ndarray,
    mixed_mask: np.ndarray,
    opacity: float,
) -> np.ndarray:
    output = blend_overlay(original_rgb, white_mask, black_mask, opacity)
    purple = np.asarray([0.72, 0.0, 0.86], dtype=np.float32)
    output[mixed_mask] = (
        (1.0 - opacity) * output[mixed_mask] + opacity * purple
    )
    return output


def metric_text(actual: np.ndarray, predicted: np.ndarray) -> str:
    intersection = int((actual & predicted).sum())
    predicted_count = int(predicted.sum())
    union = int((actual | predicted).sum())
    recall = intersection / int(actual.sum()) if np.any(actual) else 0.0
    precision = intersection / predicted_count if predicted_count else 0.0
    iou = intersection / union if union else 0.0
    return f"R {recall:.3f} | P {precision:.3f} | IoU {iou:.3f}"


def make_figure(
    selected: list[dict[str, Any]],
    no_guidance_images: np.ndarray,
    cfg_images: np.ndarray,
    predictions: np.ndarray,
    threshold: float,
    opacity: float,
    output_path: Path,
    class_selection: str,
) -> None:
    no_guidance_masks = absolute_mask(no_guidance_images, threshold)
    cfg_masks = absolute_mask(cfg_images, threshold)
    predicted_masks = absolute_mask(predictions, threshold)
    white_masks, black_masks = saturation_masks(predictions, threshold)
    mixed_masks = predicted_masks & ~(white_masks | black_masks)
    figure, axes = plt.subplots(
        len(selected),
        3,
        figsize=(12.0, 35.0),
        gridspec_kw={"wspace": 0.05, "hspace": 0.075},
        squeeze=False,
    )
    axes[0, 0].set_title(
        "No-guidance conditional sample (w=1)", fontsize=11, weight="bold"
    )
    axes[0, 1].set_title("CFG sample (w=2)", fontsize=11, weight="bold")
    axes[0, 2].set_title(
        rf"Prediction overlay ($\tau={threshold:.2f}$)",
        fontsize=11,
        weight="bold",
    )

    for index, row in enumerate(selected):
        no_guidance_rgb = image_rgb(no_guidance_images[index])
        cfg_rgb = image_rgb(cfg_images[index])
        overlay = blend_signed_overlay(
            cfg_rgb,
            white_masks[index],
            black_masks[index],
            mixed_masks[index],
            opacity,
        )
        axes[index, 0].imshow(no_guidance_rgb, interpolation="nearest")
        axes[index, 1].imshow(cfg_rgb, interpolation="nearest")
        axes[index, 2].imshow(overlay, interpolation="nearest")
        axes[index, 0].text(
            0.98,
            0.03,
            f"Satu. Area {no_guidance_masks[index].mean() * 100:.1f}%",
            transform=axes[index, 0].transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.62, "pad": 1.6, "edgecolor": "none"},
        )
        axes[index, 1].text(
            0.98,
            0.03,
            f"Satu. Area {cfg_masks[index].mean() * 100:.1f}%",
            transform=axes[index, 1].transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.62, "pad": 1.6, "edgecolor": "none"},
        )
        axes[index, 2].text(
            0.98,
            0.03,
            metric_text(cfg_masks[index], predicted_masks[index])
            + "\n"
            + f"red {white_masks[index].mean() * 100:.1f}% | "
            + f"blue {black_masks[index].mean() * 100:.1f}% | "
            + f"mixed {mixed_masks[index].mean() * 100:.1f}%",
            transform=axes[index, 2].transAxes,
            ha="right",
            va="bottom",
            fontsize=7.0,
            color="white",
            linespacing=1.05,
            bbox={"facecolor": "black", "alpha": 0.62, "pad": 1.6, "edgecolor": "none"},
        )
        axes[index, 0].set_ylabel(
            f"rank {row['rank']:02d} | class {row['class_idx']} | seed {row['seed']}",
            fontsize=8.3,
            rotation=0,
            ha="right",
            va="center",
            labelpad=90,
        )
        for axis in axes[index]:
            axis.set_xticks([])
            axis.set_yticks([])

    selection_label = (
        "Highest-recall RIS transitions across distinct classes"
        if class_selection == "distinct"
        else "Highest-recall RIS transitions"
    )
    figure.suptitle(
        selection_label + " ranked at $\\tau=0.95$"
        + rf" | displayed threshold $\tau={threshold:.2f}$",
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
            Patch(
                facecolor=(0.72, 0.0, 0.86),
                alpha=opacity,
                label=r"Mixed signs; all predicted $|RGB|>\tau$",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.984),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    figure.subplots_adjust(left=0.20, right=0.99, top=0.970, bottom=0.008)
    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)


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
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--raw-output", type=Path, default=DEFAULT_RAW_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--n-examples", type=int, default=20)
    parser.add_argument("--selection-threshold", type=float, default=0.95)
    parser.add_argument("--minimum-cfg-coverage", type=float, default=0.20)
    parser.add_argument("--no-guidance-weight", type=float, default=1.0)
    parser.add_argument("--cfg-weight", type=float, default=2.0)
    parser.add_argument(
        "--class-selection",
        choices=("distinct", "unrestricted"),
        default="distinct",
        help="Use at most one sample per class or rank all samples globally",
    )
    parser.add_argument(
        "--display-thresholds", type=parse_thresholds, default=(0.95, 0.90, 0.85)
    )
    parser.add_argument("--opacity", type=float, default=0.48)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--reuse-raw",
        action="store_true",
        help="Reuse images and linear predictions from --raw-output",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.n_examples <= 0:
        raise ValueError("n-examples must be positive")
    if not 0.0 < args.minimum_cfg_coverage <= 1.0:
        raise ValueError("minimum-cfg-coverage must lie in (0, 1]")
    if not 0.0 < args.opacity < 1.0:
        raise ValueError("opacity must lie in (0, 1)")
    selected, candidate_count, eligible_class_count = select_high_recall_samples(
        args.raw_root,
        args.n_examples,
        args.selection_threshold,
        args.minimum_cfg_coverage,
        args.no_guidance_weight,
        args.cfg_weight,
        args.class_selection,
    )
    save_selection(args.selection, selected)
    print(
        f"[selection] candidates={candidate_count} selected={len(selected)} "
        f"eligible_classes={eligible_class_count} "
        f"selected_classes={len({row['class_idx'] for row in selected})}",
        flush=True,
    )
    if args.reuse_raw:
        with np.load(args.raw_output) as cached:
            cached_classes = np.asarray(cached["class_indices"], dtype=np.int32)
            cached_rows = np.asarray(cached["row_indices"], dtype=np.int32)
            cached_seeds = np.asarray(cached["seeds"], dtype=np.int64)
            no_guidance_images = np.asarray(
                cached["no_guidance_images"], dtype=np.float32
            )
            cfg_images = np.asarray(cached["cfg_images"], dtype=np.float32)
            predictions = np.asarray(
                cached["linear_cfg_predictions"], dtype=np.float32
            )
        expected_classes = np.asarray(
            [row["class_idx"] for row in selected], dtype=np.int32
        )
        expected_rows = np.asarray(
            [row["row_index"] for row in selected], dtype=np.int32
        )
        expected_seeds = np.asarray(
            [row["seed"] for row in selected], dtype=np.int64
        )
        if not (
            np.array_equal(cached_classes, expected_classes)
            and np.array_equal(cached_rows, expected_rows)
            and np.array_equal(cached_seeds, expected_seeds)
        ):
            raise ValueError("cached predictions do not match the selected samples")
    else:
        no_guidance_images = load_images(
            selected, args.data_root, args.no_guidance_weight
        )
        cfg_images = load_images(selected, args.data_root, args.cfg_weight)
        device = resolve_device(args.device)
        predictions = predict_samples(
            selected, args.data_root, args.cfg_weight, device
        )
    validate_selection_counts(
        selected,
        no_guidance_images,
        cfg_images,
        predictions,
        args.selection_threshold,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    figure_paths: dict[str, Path] = {}
    for threshold in args.display_thresholds:
        threshold_tag = f"{threshold:.2f}".replace(".", "")
        figure_path = (
            args.output_root
            / f"high_recall_transition_overlay_tau{threshold_tag}_20x3.png"
        )
        make_figure(
            selected,
            no_guidance_images,
            cfg_images,
            predictions,
            threshold,
            args.opacity,
            figure_path,
            args.class_selection,
        )
        figure_paths[f"{threshold:.2f}"] = figure_path.resolve()
        print(f"[figure] {figure_path}", flush=True)
    if not args.reuse_raw:
        atomic_savez(
            args.raw_output,
            class_indices=np.asarray(
                [row["class_idx"] for row in selected], dtype=np.int32
            ),
            row_indices=np.asarray(
                [row["row_index"] for row in selected], dtype=np.int32
            ),
            seeds=np.asarray([row["seed"] for row in selected], dtype=np.int64),
            no_guidance_images=no_guidance_images,
            cfg_images=cfg_images,
            linear_cfg_predictions=predictions,
            selection_threshold=np.asarray(
                args.selection_threshold, dtype=np.float64
            ),
            display_thresholds=np.asarray(
                args.display_thresholds, dtype=np.float64
            ),
        )
    atomic_json(
        args.manifest,
        {
            "selection": {
                "candidate_count": candidate_count,
                "eligible_class_count": eligible_class_count,
                "class_selection": args.class_selection,
                "ranking": "sample recall descending, precision descending, CFG saturation area descending",
                "selection_threshold": args.selection_threshold,
                "minimum_cfg_coverage": args.minimum_cfg_coverage,
                "no_guidance_requirement": "zero actual RIS pixels",
                "no_guidance_weight": args.no_guidance_weight,
                "cfg_weight": args.cfg_weight,
                "prediction_method": "Full linear CFG Sampler",
                "samples": selected,
            },
            "display_thresholds": args.display_thresholds,
            "red_mask": "all three predicted RGB channels > threshold",
            "blue_mask": "all three predicted RGB channels < -threshold",
            "purple_mask": "mixed RGB signs with all three predicted absolute channel values > threshold",
            "figures": figure_paths,
            "selection_csv": args.selection.resolve(),
            "raw_output": args.raw_output.resolve(),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
