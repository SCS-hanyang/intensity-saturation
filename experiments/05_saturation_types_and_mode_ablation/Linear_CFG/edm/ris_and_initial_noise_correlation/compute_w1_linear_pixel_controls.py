#!/usr/bin/env python3
"""Compute raw, pixel-centered, and seed-shuffled w=1 pixel-pair controls."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from predict_ris_masks import load_statistics, validate_inputs
from ris_overlap_common import (
    DEFAULT_DATA_ROOT,
    DIMENSION,
    atomic_savez,
    build_sigma_schedule,
    discover_classes,
    linear_heun_gain,
    make_initial_noise,
    probability_ode_gain,
    resolve_device,
)


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/compute_w1_linear_pixel_controls.py').parent
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "results" / "w1_linear_pixel_controls"
METHODS = ("full_heun", "full_probability_ode")
CONDITIONS = ("raw_paired", "centered_paired", "centered_shuffled")


def empty_stats(device: torch.device, bins: int) -> dict[str, Any]:
    return {
        "histogram": torch.zeros((bins, bins), dtype=torch.int64, device=device),
        "count": 0,
        "outside_histogram": 0,
        "sum_x": 0.0,
        "sum_y": 0.0,
        "sum_x2": 0.0,
        "sum_y2": 0.0,
        "sum_xy": 0.0,
        "sum_abs_error": 0.0,
        "min_x": float("inf"),
        "max_x": float("-inf"),
        "min_y": float("inf"),
        "max_y": float("-inf"),
    }


@torch.inference_mode()
def update_stats(
    stats: dict[str, Any],
    predicted: torch.Tensor,
    actual: torch.Tensor,
    histogram_limit: float,
    bins: int,
) -> None:
    x = predicted.reshape(-1)
    y = actual.reshape(-1)
    if x.shape != y.shape:
        raise ValueError(f"pair shape mismatch: {x.shape} vs {y.shape}")
    count = x.numel()
    error = (y - x).abs()
    stats["count"] += count
    for name, values in (
        ("sum_x", x),
        ("sum_y", y),
        ("sum_x2", x * x),
        ("sum_y2", y * y),
        ("sum_xy", x * y),
        ("sum_abs_error", error),
    ):
        stats[name] += float(values.sum(dtype=torch.float64).item())
    stats["min_x"] = min(stats["min_x"], float(x.min().item()))
    stats["max_x"] = max(stats["max_x"], float(x.max().item()))
    stats["min_y"] = min(stats["min_y"], float(y.min().item()))
    stats["max_y"] = max(stats["max_y"], float(y.max().item()))

    valid = (
        (x >= -histogram_limit)
        & (x <= histogram_limit)
        & (y >= -histogram_limit)
        & (y <= histogram_limit)
    )
    valid_count = int(valid.sum().item())
    stats["outside_histogram"] += count - valid_count
    if valid_count:
        scale = bins / (2.0 * histogram_limit)
        x_bin = torch.floor((x[valid] + histogram_limit) * scale).to(torch.int64)
        y_bin = torch.floor((y[valid] + histogram_limit) * scale).to(torch.int64)
        x_bin.clamp_(0, bins - 1)
        y_bin.clamp_(0, bins - 1)
        flat_bin = y_bin * bins + x_bin
        stats["histogram"].add_(
            torch.bincount(flat_bin, minlength=bins * bins).reshape(bins, bins)
        )


@torch.inference_mode()
def predict_both(
    seed_values: np.ndarray,
    sigma_max: float,
    class_mean: torch.Tensor,
    basis: torch.Tensor,
    heun_gain: torch.Tensor,
    ode_gain: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    noise = make_initial_noise(seed_values.tolist()).to(device)
    coefficients = noise.mul(sigma_max).sub(class_mean.unsqueeze(0)) @ basis
    outputs = {
        "full_heun": (coefficients * heun_gain.unsqueeze(0)) @ basis.T,
        "full_probability_ode": (coefficients * ode_gain.unsqueeze(0)) @ basis.T,
    }
    for output in outputs.values():
        output.add_(class_mean.unsqueeze(0))
    return outputs


@torch.inference_mode()
def compute_class(class_idx: int, args: argparse.Namespace) -> Path:
    device = resolve_device(args.device)
    final, seeds, config, meta = validate_inputs(args.data_root, class_idx, None)
    if not np.isclose(float(meta["weight"]), 1.0):
        raise ValueError(f"class {class_idx} source is not w=1")
    if len(seeds) != 10_000:
        raise ValueError(f"class {class_idx} has {len(seeds)} samples, expected 10000")

    class_mean, basis, eigenvalues, covariance_payload = load_statistics(
        args.data_root, class_idx, device
    )
    schedule = build_sigma_schedule(
        int(config.get("num_steps", 32)),
        float(config.get("sigma_min", 0.002)),
        float(config.get("sigma_max", 80.0)),
        float(config.get("rho", 7.0)),
    )
    sigma_max = float(config.get("sigma_max", 80.0))
    heun_gain = linear_heun_gain(eigenvalues.cpu(), schedule).to(
        device=device, dtype=torch.float32
    )
    ode_gain = probability_ode_gain(eigenvalues.cpu(), sigma_max).to(
        device=device, dtype=torch.float32
    )

    # Pass 1: empirical mean over the 10,000 generated/predicted values at each
    # class-channel-spatial coordinate. Separate centering removes all fixed
    # class/pixel structure while retaining within-coordinate seed variation.
    actual_sum = torch.zeros(DIMENSION, dtype=torch.float64, device=device)
    prediction_sum = {
        method: torch.zeros(DIMENSION, dtype=torch.float64, device=device)
        for method in METHODS
    }
    started = time.perf_counter()
    for start in range(0, len(seeds), args.batch_size):
        stop = min(start + args.batch_size, len(seeds))
        actual = torch.from_numpy(
            np.asarray(final[start:stop], dtype=np.float32)
        ).to(device).reshape(stop - start, DIMENSION)
        actual_sum.add_(actual.sum(dim=0, dtype=torch.float64))
        outputs = predict_both(
            seeds[start:stop],
            sigma_max,
            class_mean,
            basis,
            heun_gain,
            ode_gain,
            device,
        )
        for method in METHODS:
            prediction_sum[method].add_(
                outputs[method].sum(dim=0, dtype=torch.float64)
            )
        del actual, outputs
    actual_empirical_mean = (actual_sum / len(seeds)).to(torch.float32)
    prediction_empirical_mean = {
        method: (prediction_sum[method] / len(seeds)).to(torch.float32)
        for method in METHODS
    }
    print(
        f"[class {class_idx:03d}] means complete "
        f"elapsed={time.perf_counter() - started:.1f}s",
        flush=True,
    )

    stats = {
        (method, condition): empty_stats(device, args.bins)
        for method in METHODS
        for condition in CONDITIONS
    }
    indices = np.arange(len(seeds), dtype=np.int64)
    shuffled_indices = (indices + args.seed_shift) % len(seeds)

    # Pass 2: accumulate raw same-seed pairs, separately centered same-seed
    # pairs, and centered pairs after a within-class cyclic seed permutation.
    for start in range(0, len(seeds), args.batch_size):
        stop = min(start + args.batch_size, len(seeds))
        actual = torch.from_numpy(
            np.asarray(final[start:stop], dtype=np.float32)
        ).to(device).reshape(stop - start, DIMENSION)
        actual_centered = actual - actual_empirical_mean.unsqueeze(0)
        paired_count = stop - start
        combined_seeds = np.concatenate(
            (
                seeds[start:stop],
                seeds[shuffled_indices[start:stop]],
            )
        )
        outputs = predict_both(
            combined_seeds,
            sigma_max,
            class_mean,
            basis,
            heun_gain,
            ode_gain,
            device,
        )
        for method in METHODS:
            paired = outputs[method][:paired_count]
            shuffled = outputs[method][paired_count:]
            mean = prediction_empirical_mean[method].unsqueeze(0)
            update_stats(
                stats[(method, "raw_paired")],
                paired,
                actual,
                args.histogram_limit,
                args.bins,
            )
            update_stats(
                stats[(method, "centered_paired")],
                paired - mean,
                actual_centered,
                args.histogram_limit,
                args.bins,
            )
            update_stats(
                stats[(method, "centered_shuffled")],
                shuffled - mean,
                actual_centered,
                args.histogram_limit,
                args.bins,
            )
        del actual, actual_centered, combined_seeds, outputs
        if stop == len(seeds) or stop % max(args.batch_size * 10, 1) == 0:
            print(
                f"[class {class_idx:03d}] controls {stop}/{len(seeds)} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )

    arrays: dict[str, Any] = {
        "schema_version": np.asarray(1, dtype=np.int16),
        "class_idx": np.asarray(class_idx, dtype=np.int32),
        "weight": np.asarray(1.0, dtype=np.float64),
        "n_samples": np.asarray(len(seeds), dtype=np.int64),
        "pixels_per_sample": np.asarray(DIMENSION, dtype=np.int64),
        "methods": np.asarray(METHODS),
        "conditions": np.asarray(CONDITIONS),
        "seed_shift": np.asarray(args.seed_shift, dtype=np.int64),
        "histogram_edges": np.linspace(
            -args.histogram_limit,
            args.histogram_limit,
            args.bins + 1,
            dtype=np.float64,
        ),
    }
    for method in METHODS:
        for condition in CONDITIONS:
            prefix = f"{method}_{condition}"
            condition_stats = stats[(method, condition)]
            arrays[f"histogram_{prefix}"] = condition_stats["histogram"].cpu().numpy()
            for key, value in condition_stats.items():
                if key == "histogram":
                    continue
                dtype = (
                    np.int64
                    if key in ("count", "outside_histogram")
                    else np.float64
                )
                arrays[f"{key}_{prefix}"] = np.asarray(value, dtype=dtype)

    output_path = args.output_root / "classes" / f"class_{class_idx:03d}.npz"
    atomic_savez(output_path, **arrays)
    print(
        f"[class {class_idx:03d}] saved {output_path} "
        f"elapsed={time.perf_counter() - started:.1f}s",
        flush=True,
    )
    del (
        covariance_payload,
        basis,
        eigenvalues,
        class_mean,
        heun_gain,
        ode_gain,
        final,
        actual_sum,
        prediction_sum,
        actual_empirical_mean,
        prediction_empirical_mean,
        stats,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--classes", type=int, nargs="+")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bins", type=int, default=512)
    parser.add_argument("--histogram-limit", type=float, default=4.0)
    parser.add_argument(
        "--seed-shift",
        type=int,
        default=1,
        help="within-class cyclic permutation offset for the shuffled control",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("shard-id must satisfy 0 <= shard-id < num-shards")
    if args.batch_size < 1 or args.bins < 2 or args.histogram_limit <= 0:
        raise ValueError("batch size, bins, and histogram limit must be positive")
    all_classes = (
        discover_classes(args.data_root)
        if args.classes is None
        else sorted(set(args.classes))
    )
    classes = all_classes[args.shard_id :: args.num_shards]
    (args.output_root / "classes").mkdir(parents=True, exist_ok=True)
    print(
        f"[setup] w=1 controls shard={args.shard_id}/{args.num_shards} "
        f"classes={classes} output={args.output_root}",
        flush=True,
    )
    for class_idx in classes:
        output_path = args.output_root / "classes" / f"class_{class_idx:03d}.npz"
        if output_path.is_file() and not args.overwrite:
            print(f"[class {class_idx:03d}] complete, skipping", flush=True)
            continue
        compute_class(class_idx, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
