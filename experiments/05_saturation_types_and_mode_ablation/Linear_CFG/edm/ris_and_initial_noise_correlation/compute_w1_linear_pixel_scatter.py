#!/usr/bin/env python3
"""Accumulate all-pixel w=1 prediction/actual scatter counts by class."""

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


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/compute_w1_linear_pixel_scatter.py').parent
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "results" / "w1_linear_pixel_scatter"
METHODS = ("full_heun", "full_probability_ode")


def empty_method_stats(device: torch.device, bins: int) -> dict[str, Any]:
    return {
        "histogram": torch.zeros((bins, bins), dtype=torch.int64, device=device),
        "count": 0,
        "outside_histogram": 0,
        "sum_x": 0.0,
        "sum_x2": 0.0,
        "sum_xy": 0.0,
        "sum_abs_error": 0.0,
        "min_x": float("inf"),
        "max_x": float("-inf"),
        "center_count": 0,
        "center_abs_error": 0.0,
        "boundary_count": 0,
        "boundary_abs_error": 0.0,
        "far_count": 0,
        "far_abs_error": 0.0,
    }


@torch.inference_mode()
def update_method_stats(
    stats: dict[str, Any],
    predicted: torch.Tensor,
    actual: torch.Tensor,
    histogram_limit: float,
    bins: int,
) -> None:
    x = predicted.reshape(-1)
    y = actual.reshape(-1)
    error = (y - x).abs()
    count = x.numel()

    stats["count"] += count
    stats["sum_x"] += float(x.sum(dtype=torch.float64).item())
    stats["sum_x2"] += float((x * x).sum(dtype=torch.float64).item())
    stats["sum_xy"] += float((x * y).sum(dtype=torch.float64).item())
    stats["sum_abs_error"] += float(error.sum(dtype=torch.float64).item())
    stats["min_x"] = min(stats["min_x"], float(x.min().item()))
    stats["max_x"] = max(stats["max_x"], float(x.max().item()))

    region_masks = {
        "center": x.abs() < 0.25,
        "boundary": (x.abs() >= 0.90) & (x.abs() <= 1.10),
        "far": x.abs() > 1.50,
    }
    for name, mask in region_masks.items():
        region_count = int(mask.sum().item())
        stats[f"{name}_count"] += region_count
        if region_count:
            stats[f"{name}_abs_error"] += float(
                error[mask].sum(dtype=torch.float64).item()
            )

    scale = bins / (2.0 * histogram_limit)
    valid = (
        (x >= -histogram_limit)
        & (x <= histogram_limit)
        & (y >= -histogram_limit)
        & (y <= histogram_limit)
    )
    valid_count = int(valid.sum().item())
    stats["outside_histogram"] += count - valid_count
    if valid_count:
        x_bin = torch.floor((x[valid] + histogram_limit) * scale).to(torch.int64)
        y_bin = torch.floor((y[valid] + histogram_limit) * scale).to(torch.int64)
        x_bin.clamp_(0, bins - 1)
        y_bin.clamp_(0, bins - 1)
        flat_bin = y_bin * bins + x_bin
        stats["histogram"].add_(
            torch.bincount(flat_bin, minlength=bins * bins).reshape(bins, bins)
        )


@torch.inference_mode()
def compute_class(class_idx: int, args: argparse.Namespace) -> Path:
    device = resolve_device(args.device)
    final, seeds, config, meta = validate_inputs(args.data_root, class_idx, None)
    if not np.isclose(float(meta["weight"]), 1.0):
        raise ValueError(f"class {class_idx} source is not w=1")
    if len(seeds) != 10_000:
        raise ValueError(f"class {class_idx} has {len(seeds)} samples, expected 10000")

    mean, basis, eigenvalues, covariance_payload = load_statistics(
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
    stats = {
        method: empty_method_stats(device, args.bins) for method in METHODS
    }
    actual_count = 0
    sum_y = 0.0
    sum_y2 = 0.0
    min_y = float("inf")
    max_y = float("-inf")

    started = time.perf_counter()
    for start in range(0, len(seeds), args.batch_size):
        stop = min(start + args.batch_size, len(seeds))
        actual = torch.from_numpy(
            np.asarray(final[start:stop], dtype=np.float32)
        ).to(device).reshape(stop - start, DIMENSION)
        if not torch.isfinite(actual).all():
            raise ValueError(f"non-finite actual pixels in class {class_idx}")

        y = actual.reshape(-1)
        actual_count += y.numel()
        sum_y += float(y.sum(dtype=torch.float64).item())
        sum_y2 += float((y * y).sum(dtype=torch.float64).item())
        min_y = min(min_y, float(y.min().item()))
        max_y = max(max_y, float(y.max().item()))

        noise = make_initial_noise(seeds[start:stop].tolist()).to(device)
        initial_centered = noise.mul(sigma_max).sub(mean.unsqueeze(0))
        coefficients = initial_centered @ basis

        full_heun = (coefficients * heun_gain.unsqueeze(0)) @ basis.T
        full_heun.add_(mean.unsqueeze(0))
        update_method_stats(
            stats["full_heun"],
            full_heun,
            actual,
            args.histogram_limit,
            args.bins,
        )
        del full_heun

        full_ode = (coefficients * ode_gain.unsqueeze(0)) @ basis.T
        full_ode.add_(mean.unsqueeze(0))
        update_method_stats(
            stats["full_probability_ode"],
            full_ode,
            actual,
            args.histogram_limit,
            args.bins,
        )
        del full_ode, actual, y, noise, initial_centered, coefficients

        if stop == len(seeds) or stop % max(args.batch_size * 10, 1) == 0:
            print(
                f"[class {class_idx:03d}] {stop}/{len(seeds)} "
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
        "histogram_edges": np.linspace(
            -args.histogram_limit,
            args.histogram_limit,
            args.bins + 1,
            dtype=np.float64,
        ),
        "actual_count": np.asarray(actual_count, dtype=np.int64),
        "sum_y": np.asarray(sum_y, dtype=np.float64),
        "sum_y2": np.asarray(sum_y2, dtype=np.float64),
        "min_y": np.asarray(min_y, dtype=np.float32),
        "max_y": np.asarray(max_y, dtype=np.float32),
    }
    for method in METHODS:
        method_stats = stats[method]
        arrays[f"histogram_{method}"] = method_stats["histogram"].cpu().numpy()
        for key, value in method_stats.items():
            if key == "histogram":
                continue
            dtype = np.int64 if key.endswith("count") or key == "outside_histogram" else np.float64
            arrays[f"{key}_{method}"] = np.asarray(value, dtype=dtype)

    output_path = args.output_root / "classes" / f"class_{class_idx:03d}.npz"
    atomic_savez(output_path, **arrays)
    print(
        f"[class {class_idx:03d}] saved {output_path} "
        f"pairs={actual_count:,} elapsed={time.perf_counter() - started:.1f}s",
        flush=True,
    )
    del covariance_payload, basis, eigenvalues, mean, heun_gain, ode_gain, final, stats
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
        f"[setup] w=1 shard={args.shard_id}/{args.num_shards} "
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
