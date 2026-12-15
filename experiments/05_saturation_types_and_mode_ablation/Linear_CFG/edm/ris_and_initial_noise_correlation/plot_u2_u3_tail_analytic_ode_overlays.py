#!/usr/bin/env python3
"""Overlay full analytic probability-ODE saturation predictions on u2/u3 tails."""

from __future__ import annotations

import argparse
import csv
import gc
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from ris_overlap_common import (
    DIMENSION,
    IMAGE_SHAPE,
    N_PIXELS,
    atomic_json,
    atomic_savez,
    load_json,
    make_initial_noise,
    probability_ode_gain,
    resolve_device,
    torch_load,
)


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_u2_u3_tail_analytic_ode_overlays.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_SELECTION = (
    DEFAULT_RESULTS_ROOT / "tables" / "u2_u3_abs_z_gt_2p5_examples.csv"
)
DEFAULT_CACHE = (
    DEFAULT_RESULTS_ROOT
    / "u2_u3_tail_examples"
    / "full_analytic_ode_predictions.npz"
)
DEFAULT_MANIFEST = (
    DEFAULT_RESULTS_ROOT
    / "u2_u3_tail_examples"
    / "full_analytic_ode_overlay_manifest.json"
)
THRESHOLD = 0.95
SAMPLES_PER_DIRECTION = 20
RED = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
BLUE = np.asarray([0.0, 0.25, 1.0], dtype=np.float32)


def load_selection(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected: list[dict[str, Any]] = []
    for row in rows:
        selected.append(
            {
                **row,
                "rank": int(row["rank"]),
                "class_idx": int(row["class_idx"]),
                "sample_index": int(row["sample_index"]),
                "seed": int(row["seed"]),
                "z": float(row["z"]),
                "abs_z": float(row["abs_z"]),
                "ris_coverage_alpha095": float(row["ris_coverage_alpha095"]),
            }
        )
    if len(selected) != 2 * SAMPLES_PER_DIRECTION:
        raise ValueError(f"expected 40 selected samples, found {len(selected)}")
    if len({row["class_idx"] for row in selected}) != len(selected):
        raise ValueError("the u2/u3 selection must use distinct classes")
    for rank in (2, 3):
        direction = [row for row in selected if row["rank"] == rank]
        if len(direction) != SAMPLES_PER_DIRECTION:
            raise ValueError(f"expected 20 u{rank} samples, found {len(direction)}")
        if any(row["abs_z"] <= 2.5 for row in direction):
            raise ValueError(f"u{rank} selection contains a sample with |z| <= 2.5")
    return selected


def load_mean(path: Path) -> torch.Tensor:
    value = torch_load(path)
    if isinstance(value, dict):
        for key in ("mean", "mu", "mean_cond", "mean_good_cond"):
            if key in value:
                value = value[key]
                break
    mean = torch.as_tensor(value).reshape(-1).to(torch.float32)
    if mean.numel() != DIMENSION:
        raise ValueError(f"unexpected mean shape in {path}: {tuple(mean.shape)}")
    return mean


def load_originals(
    selected: Sequence[dict[str, Any]], data_root: Path
) -> np.ndarray:
    originals = np.empty((len(selected), *IMAGE_SHAPE), dtype=np.float32)
    for position, row in enumerate(selected):
        final_path = (
            data_root
            / f"class_{row['class_idx']}"
            / "cfg_samples"
            / "cfg"
            / "w1"
            / "final.npy"
        )
        final = np.load(final_path, mmap_mode="r")
        originals[position] = np.asarray(
            final[row["sample_index"]], dtype=np.float32
        )
        del final
    return originals


@torch.inference_mode()
def predict_full_analytic_ode(
    selected: Sequence[dict[str, Any]],
    data_root: Path,
    device: torch.device,
) -> np.ndarray:
    predictions = np.empty((len(selected), *IMAGE_SHAPE), dtype=np.float32)
    started = time.perf_counter()
    for position, row in enumerate(selected):
        class_idx = int(row["class_idx"])
        class_root = data_root / f"class_{class_idx}"
        config = load_json(class_root / "cfg_samples" / "config.json")
        sigma_max = float(config["sigma_max"])
        mean_cpu = load_mean(class_root / "mean.pt")
        covariance_payload = torch_load(class_root / "covariance.pt", mmap=True)
        if not isinstance(covariance_payload, (tuple, list)) or len(covariance_payload) < 2:
            raise TypeError(f"unexpected covariance payload for class {class_idx}")
        basis_cpu = torch.as_tensor(covariance_payload[0])
        eigenvalues_cpu = torch.as_tensor(covariance_payload[1]).reshape(-1)
        if tuple(basis_cpu.shape) != (DIMENSION, DIMENSION):
            raise ValueError(
                f"unexpected covariance basis shape for class {class_idx}: "
                f"{tuple(basis_cpu.shape)}"
            )
        if eigenvalues_cpu.numel() != DIMENSION:
            raise ValueError(
                f"unexpected covariance spectrum for class {class_idx}: "
                f"{tuple(eigenvalues_cpu.shape)}"
            )

        basis = basis_cpu.to(device=device, dtype=torch.float32)
        mean = mean_cpu.to(device=device, dtype=torch.float32)
        gain = probability_ode_gain(eigenvalues_cpu, sigma_max).to(
            device=device, dtype=torch.float32
        )
        noise = make_initial_noise([int(row["seed"])]).to(device)
        centered_initial = noise.mul(sigma_max).sub(mean.unsqueeze(0))
        coefficients = centered_initial @ basis
        prediction = (coefficients * gain.unsqueeze(0)) @ basis.T
        prediction.add_(mean.unsqueeze(0))
        if not torch.isfinite(prediction).all():
            raise FloatingPointError(
                f"non-finite analytic ODE prediction for class {class_idx}"
            )
        predictions[position] = (
            prediction[0]
            .reshape(IMAGE_SHAPE)
            .to(device="cpu", dtype=torch.float32)
            .numpy()
        )
        print(
            f"[prediction] {position + 1:02d}/{len(selected)} "
            f"class={class_idx} seed={row['seed']} "
            f"elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )
        del (
            config,
            mean_cpu,
            covariance_payload,
            basis_cpu,
            eigenvalues_cpu,
            basis,
            mean,
            gain,
            noise,
            centered_initial,
            coefficients,
            prediction,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return predictions


def signed_saturation_masks(
    predictions: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    red = np.all(predictions > threshold, axis=1)
    blue = np.all(predictions < -threshold, axis=1)
    absolute = np.all(np.abs(predictions) > threshold, axis=1)
    if np.any(red & blue):
        raise AssertionError("positive and negative saturation masks must be disjoint")
    mixed = absolute & ~(red | blue)
    return red, blue, mixed


def image_rgb(image: np.ndarray) -> np.ndarray:
    return np.clip((image.transpose(1, 2, 0) + 1.0) / 2.0, 0.0, 1.0)


def overlay_prediction(
    original: np.ndarray,
    red_mask: np.ndarray,
    blue_mask: np.ndarray,
    opacity: float,
) -> np.ndarray:
    overlay = image_rgb(original)
    overlay[red_mask] = (1.0 - opacity) * overlay[red_mask] + opacity * RED
    overlay[blue_mask] = (1.0 - opacity) * overlay[blue_mask] + opacity * BLUE
    return overlay


def validate_against_existing_counts(
    selected: Sequence[dict[str, Any]],
    predictions: np.ndarray,
    results_root: Path,
    threshold: float,
) -> int:
    predicted_absolute = np.all(np.abs(predictions) > threshold, axis=1)
    matched = 0
    for position, row in enumerate(selected):
        raw_path = (
            results_root
            / "ris_mask_prediction"
            / "raw"
            / f"class_{row['class_idx']:03d}.npz"
        )
        if not raw_path.is_file():
            continue
        with np.load(raw_path) as data:
            alpha_matches = np.flatnonzero(
                np.isclose(data["ris_thresholds"].astype(np.float64), threshold)
            )
            method_matches = np.flatnonzero(
                data["method_ids"].astype(str) == "full_probability_ode"
            )
            seed_matches = np.flatnonzero(data["seeds"] == row["seed"])
            if not (
                len(alpha_matches) == len(method_matches) == len(seed_matches) == 1
            ):
                raise ValueError(f"could not locate validation row in {raw_path}")
            stored_count = int(
                data["predicted_count"][
                    int(alpha_matches[0]),
                    int(method_matches[0]),
                    int(seed_matches[0]),
                ]
            )
        direct_count = int(predicted_absolute[position].sum())
        if stored_count != direct_count:
            raise AssertionError(
                f"full analytic ODE count mismatch for class {row['class_idx']}, "
                f"seed {row['seed']}: stored={stored_count}, direct={direct_count}"
            )
        matched += 1
    return matched


def save_augmented_table(
    selected: Sequence[dict[str, Any]],
    red_masks: np.ndarray,
    blue_masks: np.ndarray,
    mixed_masks: np.ndarray,
    path: Path,
) -> None:
    rows: list[dict[str, Any]] = []
    for position, row in enumerate(selected):
        red_pixels = int(red_masks[position].sum())
        blue_pixels = int(blue_masks[position].sum())
        mixed_pixels = int(mixed_masks[position].sum())
        rows.append(
            {
                **row,
                "analytic_ode_red_pixels_rgb_gt_095": red_pixels,
                "analytic_ode_blue_pixels_rgb_lt_minus_095": blue_pixels,
                "analytic_ode_mixed_sign_abs_pixels": mixed_pixels,
                "analytic_ode_absolute_pixels": red_pixels
                + blue_pixels
                + mixed_pixels,
                "analytic_ode_red_coverage": red_pixels / N_PIXELS,
                "analytic_ode_blue_coverage": blue_pixels / N_PIXELS,
                "analytic_ode_absolute_coverage": (
                    red_pixels + blue_pixels + mixed_pixels
                )
                / N_PIXELS,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[table] {path}", flush=True)


def plot_direction(
    selected: Sequence[dict[str, Any]],
    originals: np.ndarray,
    red_masks: np.ndarray,
    blue_masks: np.ndarray,
    output_stem: Path,
    rank: int,
    threshold: float,
    opacity: float,
) -> None:
    positions = [
        position for position, row in enumerate(selected) if row["rank"] == rank
    ]
    if len(positions) != SAMPLES_PER_DIRECTION:
        raise ValueError(f"expected 20 u{rank} samples, found {len(positions)}")

    figure, axes = plt.subplots(8, 5, figsize=(13.0, 20.5), squeeze=False)
    for local_index, position in enumerate(positions):
        sample_row = local_index // 5
        column = local_index % 5
        original_axis = axes[2 * sample_row, column]
        overlay_axis = axes[2 * sample_row + 1, column]
        row = selected[position]
        original_axis.imshow(image_rgb(originals[position]), interpolation="nearest")
        overlay_axis.imshow(
            overlay_prediction(
                originals[position],
                red_masks[position],
                blue_masks[position],
                opacity,
            ),
            interpolation="nearest",
        )
        class_name = str(row["class_name"])
        if len(class_name) > 22:
            class_name = class_name[:19] + "..."
        original_axis.set_title(
            f"class {row['class_idx']}: {class_name}\n"
            f"seed {row['seed']} | z={row['z']:+.2f} | "
            f"actual RIS={row['ris_coverage_alpha095']:.1%}",
            fontsize=7.8,
            pad=4,
        )
        overlay_axis.set_title(
            "full analytic ODE overlay\n"
            f"red={red_masks[position].mean():.1%} | "
            f"blue={blue_masks[position].mean():.1%}",
            fontsize=7.8,
            pad=4,
        )
        for axis in (original_axis, overlay_axis):
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color("0.35")
                spine.set_linewidth(0.8)

    for sample_row in range(4):
        sign = "negative" if sample_row < 2 else "positive"
        label_color = "#2b6cb0" if sign == "negative" else "#c53030"
        axes[2 * sample_row, 0].set_ylabel(
            f"{sign} z tail\noriginal",
            color=label_color,
            fontsize=9,
            weight="bold",
        )
        axes[2 * sample_row + 1, 0].set_ylabel(
            "ODE overlay",
            color=label_color,
            fontsize=9,
            weight="bold",
        )

    figure.suptitle(
        rf"$u_{{{rank}}}$ tail samples and full analytic probability-ODE prediction",
        fontsize=16,
        y=0.987,
    )
    figure.text(
        0.5,
        0.948,
        "Each pair: original w=1 sample (top) and predicted signed-saturation "
        "regions overlaid on the same sample (bottom)",
        ha="center",
        fontsize=10,
    )
    figure.legend(
        handles=(
            Patch(
                facecolor="red",
                alpha=opacity,
                label=rf"predicted all RGB $>{threshold:.2f}$",
            ),
            Patch(
                facecolor=BLUE,
                alpha=opacity,
                label=rf"predicted all RGB $<-{threshold:.2f}$",
            ),
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.927),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    figure.text(
        0.5,
        0.012,
        r"Full-basis class-conditional Gaussian ODE: "
        r"$x_0=\mu+U\,\mathrm{diag}\!\left(\sqrt{\lambda/(\lambda+\sigma_{\max}^2)}\right)"
        r"U^\top(x_T-\mu)$.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0.035, 0.025, 0.99, 0.91), h_pad=1.05, w_pad=0.65)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)


def load_cache(
    path: Path, selected: Sequence[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        classes = data["class_indices"].astype(np.int32)
        sample_indices = data["sample_indices"].astype(np.int32)
        seeds = data["seeds"].astype(np.int64)
        originals = data["original_images"].astype(np.float32)
        predictions = data["full_analytic_ode_predictions"].astype(np.float32)
    expected_classes = np.asarray([row["class_idx"] for row in selected], dtype=np.int32)
    expected_samples = np.asarray(
        [row["sample_index"] for row in selected], dtype=np.int32
    )
    expected_seeds = np.asarray([row["seed"] for row in selected], dtype=np.int64)
    if not (
        np.array_equal(classes, expected_classes)
        and np.array_equal(sample_indices, expected_samples)
        and np.array_equal(seeds, expected_seeds)
    ):
        raise ValueError("cached predictions do not match the current selection")
    return originals, predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--opacity", type=float, default=0.58)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--reuse-predictions", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.0 < args.threshold <= 1.0:
        raise ValueError("threshold must lie in (0, 1]")
    if not 0.0 < args.opacity <= 1.0:
        raise ValueError("opacity must lie in (0, 1]")
    results_root = args.results_root.resolve()
    data_root = args.data_root.resolve()
    selected = load_selection(args.selection.resolve())
    if args.reuse_predictions:
        originals, predictions = load_cache(args.cache.resolve(), selected)
    else:
        originals = load_originals(selected, data_root)
        device = resolve_device(args.device)
        print(f"[setup] device={device} selected={len(selected)}", flush=True)
        predictions = predict_full_analytic_ode(selected, data_root, device)
        atomic_savez(
            args.cache.resolve(),
            class_indices=np.asarray(
                [row["class_idx"] for row in selected], dtype=np.int32
            ),
            sample_indices=np.asarray(
                [row["sample_index"] for row in selected], dtype=np.int32
            ),
            seeds=np.asarray([row["seed"] for row in selected], dtype=np.int64),
            original_images=originals,
            full_analytic_ode_predictions=predictions,
            threshold=np.asarray(args.threshold, dtype=np.float64),
        )
        print(f"[cache] {args.cache.resolve()}", flush=True)

    red_masks, blue_masks, mixed_masks = signed_saturation_masks(
        predictions, args.threshold
    )
    validated_count = validate_against_existing_counts(
        selected, predictions, results_root, args.threshold
    )
    print(
        f"[validation] matched existing full_probability_ode counts "
        f"for {validated_count}/{len(selected)} samples",
        flush=True,
    )
    table_path = (
        results_root
        / "tables"
        / "u2_u3_abs_z_gt_2p5_analytic_ode_examples.csv"
    )
    save_augmented_table(
        selected, red_masks, blue_masks, mixed_masks, table_path
    )
    figure_paths: dict[str, Path] = {}
    for rank in (2, 3):
        output_stem = (
            results_root
            / "figures"
            / f"u{rank}_abs_z_gt_2p5_full_analytic_ode_overlay"
        )
        plot_direction(
            selected,
            originals,
            red_masks,
            blue_masks,
            output_stem,
            rank,
            args.threshold,
            args.opacity,
        )
        figure_paths[f"u{rank}"] = output_stem.with_suffix(".png").resolve()

    atomic_json(
        args.manifest.resolve(),
        {
            "selection": args.selection.resolve(),
            "n_samples": len(selected),
            "n_unique_classes": len({row["class_idx"] for row in selected}),
            "threshold": args.threshold,
            "opacity": args.opacity,
            "predictor": "full-basis class-conditional Gaussian analytic probability ODE",
            "formula": "mu + U diag(sqrt(lambda/(lambda+sigma_max^2))) U^T (x_T-mu)",
            "red_mask": "all three predicted RGB channels > threshold",
            "blue_mask": "all three predicted RGB channels < -threshold",
            "mixed_sign_absolute_pixels": mixed_masks.sum(axis=(1, 2)),
            "validated_against_existing_count": validated_count,
            "cache": args.cache.resolve(),
            "table": table_path.resolve(),
            "figures": figure_paths,
        },
    )
    print(f"[manifest] {args.manifest.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
