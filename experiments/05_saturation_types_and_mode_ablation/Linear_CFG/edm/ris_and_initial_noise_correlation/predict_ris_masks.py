#!/usr/bin/env python3
"""Predict trained-model RIS masks from paired initial noise.

For every class this computes full-basis linear-Gaussian Heun and analytic
probability-ODE predictions, top-{1,3,5,10} analytic reconstructions, and
top-{1,3,5,10} cross-fitted affine regressions.  Both truncated families are
evaluated at three prediction thresholds.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from .ris_overlap_common import (
        COVERAGE_THRESHOLDS,
        DEFAULT_DATA_ROOT,
        DEFAULT_RESULTS_ROOT,
        DIMENSION,
        IMAGE_SHAPE,
        METHOD_IDS,
        N_FOLDS,
        PREDICTOR_SPECS,
        RIS_THRESHOLDS,
        TOP_K_VALUES,
        atomic_json,
        atomic_savez,
        build_sigma_schedule,
        class_paths,
        crossfit_affine_by_mode,
        discover_classes,
        jsonable,
        linear_heun_gain,
        load_json,
        make_initial_noise,
        probability_ode_gain,
        resolve_device,
        ris_mask,
        torch_load,
    )
except ImportError:
    from ris_overlap_common import (
        COVERAGE_THRESHOLDS,
        DEFAULT_DATA_ROOT,
        DEFAULT_RESULTS_ROOT,
        DIMENSION,
        IMAGE_SHAPE,
        METHOD_IDS,
        N_FOLDS,
        PREDICTOR_SPECS,
        RIS_THRESHOLDS,
        TOP_K_VALUES,
        atomic_json,
        atomic_savez,
        build_sigma_schedule,
        class_paths,
        crossfit_affine_by_mode,
        discover_classes,
        jsonable,
        linear_heun_gain,
        load_json,
        make_initial_noise,
        probability_ode_gain,
        resolve_device,
        ris_mask,
        torch_load,
    )


def parse_float_list(text: str) -> tuple[float, ...]:
    values = tuple(float(token.strip()) for token in text.split(",") if token.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected comma-separated floats")
    return values


def validate_inputs(
    data_root: Path, class_idx: int, max_samples: int | None
) -> tuple[np.memmap, np.ndarray, dict[str, Any], dict[str, Any]]:
    paths = class_paths(data_root, class_idx)
    config = load_json(paths["config"])
    meta = load_json(paths["meta"])
    if int(config.get("class_idx", -1)) != class_idx:
        raise ValueError(f"class mismatch in {paths['config']}")
    if int(meta.get("class_idx", -1)) != class_idx:
        raise ValueError(f"class mismatch in {paths['meta']}")
    if not math.isclose(float(meta.get("weight", math.nan)), 1.0):
        raise ValueError(f"{paths['meta']} is not w=1")
    final = np.load(paths["final"], mmap_mode="r")
    if final.ndim != 4 or tuple(final.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(f"unexpected image array shape {final.shape}")
    recorded_n = int(meta.get("n_samples", -1))
    if recorded_n != len(final):
        raise ValueError(f"sample count mismatch in {paths['meta']}")
    seed_meta = config.get("seeds", {})
    seed_start = int(seed_meta.get("start", config.get("seed_offset", 0)))
    seed_count = int(seed_meta.get("n", config.get("n_samples", len(final))))
    if seed_count != len(final):
        raise ValueError(f"seed count mismatch in {paths['config']}")
    n_samples = len(final) if max_samples is None else min(len(final), max_samples)
    seeds = np.arange(seed_start, seed_start + n_samples, dtype=np.int64)
    return final, seeds, config, meta


def load_statistics(
    data_root: Path, class_idx: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]:
    paths = class_paths(data_root, class_idx)
    mean_obj = torch_load(paths["mean"])
    mean = torch.as_tensor(mean_obj).reshape(-1).to(torch.float32)
    if mean.numel() != DIMENSION:
        raise ValueError(f"unexpected mean shape for class {class_idx}: {mean.shape}")
    covariance = torch_load(paths["covariance"], mmap=True)
    if not isinstance(covariance, (tuple, list)) or len(covariance) < 2:
        raise TypeError(f"unexpected covariance payload for class {class_idx}")
    basis_cpu = torch.as_tensor(covariance[0])
    eigenvalues_cpu = torch.as_tensor(covariance[1]).reshape(-1)
    if tuple(basis_cpu.shape) != (DIMENSION, DIMENSION):
        raise ValueError(f"unexpected basis shape for class {class_idx}: {basis_cpu.shape}")
    if eigenvalues_cpu.numel() != DIMENSION:
        raise ValueError(f"unexpected spectrum for class {class_idx}: {eigenvalues_cpu.shape}")
    if bool(torch.any(eigenvalues_cpu < -1e-7)):
        raise ValueError(f"negative covariance eigenvalue for class {class_idx}")
    basis = basis_cpu.to(device=device, dtype=torch.float32)
    eigenvalues = eigenvalues_cpu.to(device=device, dtype=torch.float32)
    mean_device = mean.to(device)
    del mean_obj, mean, basis_cpu, eigenvalues_cpu
    return mean_device, basis, eigenvalues, covariance


def update_overlap_counts(
    actual_masks: list[torch.Tensor],
    predicted: torch.Tensor,
    threshold_by_alpha: list[float],
    method_index: int,
    start: int,
    stop: int,
    predicted_count: np.ndarray,
    intersection_count: np.ndarray,
    union_count: np.ndarray,
) -> None:
    for alpha_index, predicted_threshold in enumerate(threshold_by_alpha):
        predicted_mask = ris_mask(predicted, predicted_threshold)
        actual_mask = actual_masks[alpha_index]
        predicted_count[alpha_index, method_index, start:stop] = (
            predicted_mask.sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
        )
        intersection_count[alpha_index, method_index, start:stop] = (
            (actual_mask & predicted_mask).sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
        )
        union_count[alpha_index, method_index, start:stop] = (
            (actual_mask | predicted_mask).sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
        )


@torch.inference_mode()
def analyze_class(
    class_idx: int, args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    paths = class_paths(args.data_root, class_idx)
    final, seeds, config, meta = validate_inputs(args.data_root, class_idx, args.max_samples)
    n_samples = len(seeds)
    mean, basis, eigenvalues, covariance_payload = load_statistics(
        args.data_root, class_idx, device
    )
    top_basis = basis[:, : max(TOP_K_VALUES)]

    num_steps = int(config.get("num_steps", 32))
    sigma_min = float(config.get("sigma_min", 0.002))
    sigma_max = float(config.get("sigma_max", 80.0))
    rho = float(config.get("rho", 7.0))
    schedule = build_sigma_schedule(num_steps, sigma_min, sigma_max, rho)
    heun_gain = linear_heun_gain(eigenvalues.cpu(), schedule).to(
        device=device, dtype=torch.float32
    )
    ode_gain = probability_ode_gain(eigenvalues.cpu(), sigma_max).to(
        device=device, dtype=torch.float32
    )

    n_alpha = len(args.ris_thresholds)
    n_methods = len(PREDICTOR_SPECS)
    count_shape = (n_alpha, n_methods, n_samples)
    actual_count = np.zeros((n_alpha, n_samples), dtype=np.int16)
    predicted_count = np.zeros(count_shape, dtype=np.int16)
    intersection_count = np.zeros(count_shape, dtype=np.int16)
    union_count = np.zeros(count_shape, dtype=np.int16)
    x_top = np.empty((n_samples, max(TOP_K_VALUES)), dtype=np.float32)
    y_top = np.empty_like(x_top)

    method_index = {method_id: index for index, method_id in enumerate(METHOD_IDS)}
    started = time.perf_counter()
    for start in range(0, n_samples, args.batch_size):
        stop = min(start + args.batch_size, n_samples)
        actual = torch.from_numpy(
            np.asarray(final[start:stop], dtype=np.float32)
        ).to(device).reshape(stop - start, -1)
        if not torch.isfinite(actual).all():
            raise ValueError(f"non-finite final images in rows [{start}, {stop})")
        actual_masks = [ris_mask(actual, alpha) for alpha in args.ris_thresholds]
        for alpha_index, mask in enumerate(actual_masks):
            actual_count[alpha_index, start:stop] = (
                mask.sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
            )

        noise = make_initial_noise(seeds[start:stop].tolist()).to(device)
        initial_centered = noise.mul(sigma_max).sub(mean.unsqueeze(0))
        coefficients = initial_centered @ basis
        x_top[start:stop] = coefficients[:, : max(TOP_K_VALUES)].cpu().numpy()
        y_top[start:stop] = ((actual - mean.unsqueeze(0)) @ top_basis).cpu().numpy()

        full_heun = (coefficients * heun_gain.unsqueeze(0)) @ basis.T
        full_heun.add_(mean.unsqueeze(0))
        update_overlap_counts(
            actual_masks,
            full_heun,
            list(args.ris_thresholds),
            method_index["full_heun"],
            start,
            stop,
            predicted_count,
            intersection_count,
            union_count,
        )
        del full_heun

        full_ode = (coefficients * ode_gain.unsqueeze(0)) @ basis.T
        full_ode.add_(mean.unsqueeze(0))
        update_overlap_counts(
            actual_masks,
            full_ode,
            list(args.ris_thresholds),
            method_index["full_probability_ode"],
            start,
            stop,
            predicted_count,
            intersection_count,
            union_count,
        )
        del full_ode

        for top_k in TOP_K_VALUES:
            top_ode = (
                coefficients[:, :top_k]
                * ode_gain[:top_k].unsqueeze(0)
            ) @ top_basis[:, :top_k].T
            top_ode.add_(mean.unsqueeze(0))
            for offset in (0.0, -0.1, -0.2):
                suffix = (
                    "same"
                    if offset == 0
                    else f"minus_{abs(offset):.1f}".replace(".", "p")
                )
                update_overlap_counts(
                    actual_masks,
                    top_ode,
                    [alpha + offset for alpha in args.ris_thresholds],
                    method_index[f"gaussian_top{top_k}_{suffix}"],
                    start,
                    stop,
                    predicted_count,
                    intersection_count,
                    union_count,
                )
            del top_ode
        del actual, actual_masks, noise, initial_centered, coefficients
        if stop == n_samples or stop % max(args.batch_size * 10, 1) == 0:
            print(
                f"[class {class_idx:03d}] full predictors {stop}/{n_samples} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )

    regression_prediction, regression_coefficients = crossfit_affine_by_mode(
        x_top, y_top, args.regression_folds
    )
    for start in range(0, n_samples, args.batch_size):
        stop = min(start + args.batch_size, n_samples)
        actual = torch.from_numpy(
            np.asarray(final[start:stop], dtype=np.float32)
        ).to(device).reshape(stop - start, -1)
        actual_masks = [ris_mask(actual, alpha) for alpha in args.ris_thresholds]
        predicted_coefficients = torch.from_numpy(
            regression_prediction[start:stop]
        ).to(device)
        for top_k in TOP_K_VALUES:
            regression_image = (
                predicted_coefficients[:, :top_k] @ top_basis[:, :top_k].T
            )
            regression_image.add_(mean.unsqueeze(0))
            for offset in (0.0, -0.1, -0.2):
                suffix = (
                    ""
                    if offset == 0
                    else f"_minus_{abs(offset):.1f}".replace(".", "p")
                )
                update_overlap_counts(
                    actual_masks,
                    regression_image,
                    [alpha + offset for alpha in args.ris_thresholds],
                    method_index[f"regression_top{top_k}{suffix}"],
                    start,
                    stop,
                    predicted_count,
                    intersection_count,
                    union_count,
                )
            del regression_image
        del actual, actual_masks, predicted_coefficients

    output_path = args.results_root / "raw" / f"class_{class_idx:03d}.npz"
    atomic_savez(
        output_path,
        schema_version=np.asarray(3, dtype=np.int16),
        class_idx=np.asarray(class_idx, dtype=np.int32),
        seeds=seeds,
        ris_thresholds=np.asarray(args.ris_thresholds, dtype=np.float64),
        coverage_thresholds=np.asarray(COVERAGE_THRESHOLDS, dtype=np.float64),
        method_ids=np.asarray(METHOD_IDS),
        actual_count=actual_count,
        predicted_count=predicted_count,
        intersection_count=intersection_count,
        union_count=union_count,
        regression_coefficients=regression_coefficients,
        regression_folds=np.asarray(args.regression_folds, dtype=np.int16),
        sigma_schedule=schedule.numpy(),
        heun_gain_top10=heun_gain[:10].cpu().numpy(),
        ode_gain_top10=ode_gain[:10].cpu().numpy(),
    )
    summary = {
        "class_idx": class_idx,
        "n_samples": n_samples,
        "seed_start": int(seeds[0]),
        "seed_end": int(seeds[-1]),
        "ris_thresholds": args.ris_thresholds,
        "coverage_thresholds": COVERAGE_THRESHOLDS,
        "regression_folds": args.regression_folds,
        "sampler": {
            "num_steps": num_steps,
            "sigma_min": sigma_min,
            "sigma_max": sigma_max,
            "rho": rho,
        },
        "actual_mean_coverage": {
            f"{alpha:.2f}": float(actual_count[index].mean() / (64 * 64))
            for index, alpha in enumerate(args.ris_thresholds)
        },
        "actual_cohort_sizes": {
            f"alpha_{alpha:.2f}_ge_{coverage:.2f}": int(
                np.sum(actual_count[index] >= math.ceil(coverage * 64 * 64))
            )
            for index, alpha in enumerate(args.ris_thresholds)
            for coverage in COVERAGE_THRESHOLDS
        },
        "source": {key: value for key, value in paths.items() if key != "class_dir"},
        "config": config,
        "meta": meta,
        "output": output_path,
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json(
        args.results_root / "summaries" / f"class_{class_idx:03d}.json",
        summary,
    )
    del (
        covariance_payload,
        basis,
        eigenvalues,
        mean,
        top_basis,
        heun_gain,
        ode_gain,
        final,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--classes", type=int, nargs="+")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--ris-thresholds", type=parse_float_list, default=RIS_THRESHOLDS)
    parser.add_argument("--regression-folds", type=int, default=N_FOLDS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.results_root = args.results_root.resolve()
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("shard-id must satisfy 0 <= shard-id < num-shards")
    if args.batch_size < 1 or args.regression_folds < 2:
        raise ValueError("batch-size must be positive and regression-folds >= 2")
    all_classes = (
        discover_classes(args.data_root)
        if args.classes is None
        else sorted(set(args.classes))
    )
    classes = all_classes[args.shard_id :: args.num_shards]
    device = resolve_device(args.device)
    args.results_root.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.results_root / "analysis_config.json",
        {
            "schema_version": 3,
            "data_root": args.data_root,
            "classes": all_classes,
            "n_classes": len(all_classes),
            "ris_mask": "(|R| > alpha) AND (|G| > alpha) AND (|B| > alpha)",
            "ris_thresholds": args.ris_thresholds,
            "coverage_thresholds": COVERAGE_THRESHOLDS,
            "predictors": PREDICTOR_SPECS,
            "regression": {
                "definition": "per-mode y=a*x+b with x=<x_T-mu,u_i>, y=<x_final-mu,u_i>",
                "evaluation": "deterministic sample_index modulo K cross-fitting",
                "folds": args.regression_folds,
            },
            "metric_aggregation": [
                "pixel-pooled micro within actual-coverage cohorts",
                "mean of per-sample ratios over samples with nonzero metric denominator",
            ],
        },
    )
    print(
        f"[setup] device={device} shard={args.shard_id}/{args.num_shards} "
        f"classes={classes} results={args.results_root}",
        flush=True,
    )
    for class_idx in classes:
        raw_path = args.results_root / "raw" / f"class_{class_idx:03d}.npz"
        summary_path = args.results_root / "summaries" / f"class_{class_idx:03d}.json"
        if raw_path.is_file() and summary_path.is_file() and not args.overwrite:
            print(f"[class {class_idx:03d}] complete, skipping", flush=True)
            continue
        summary = analyze_class(class_idx, args, device)
        print(
            f"[class {class_idx:03d}] done n={summary['n_samples']} "
            f"elapsed={summary['elapsed_seconds']:.1f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
