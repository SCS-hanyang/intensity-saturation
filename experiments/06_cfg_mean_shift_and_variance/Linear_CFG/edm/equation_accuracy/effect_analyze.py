#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common import (
    CHECKPOINTS,
    CHECKPOINT_SIGMAS,
    DENSE_WEIGHTS,
    RESULTS_ROOT,
    STATS_ROOT,
    atomic_json,
    discover_dense_classes,
    load_svd,
    normalized_columns,
    sample_path,
    sha256_files,
)
from effect_common import effect_statistics_from_blocks, finite_summary


HERE = Path('/path/to/workspace/Linear_CFG/edm/equation_accuracy/effect_analyze.py').parent
DEFAULT_OUTPUT_ROOT = RESULTS_ROOT / "effect_size_analysis"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Measure PC-wise CFG distribution changes and paired jackknife uncertainty.",
    )
    parser.add_argument("--stats-root", type=Path, default=STATS_ROOT)
    parser.add_argument("--base-results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--classes", type=int, nargs="*")
    parser.add_argument("--weights", type=float, nargs="+", default=list(DENSE_WEIGHTS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--seed-block-size", type=int, default=100)
    parser.add_argument("--basis-limit", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if 1.0 not in args.weights:
        parser.error("weights must include the conditional baseline w=1")
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        parser.error("shard-id must lie in [0,num-shards)")
    if args.batch_size <= 0 or args.seed_block_size <= 1:
        parser.error("batch-size and seed-block-size must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested and is unavailable")
    return args


def choose_classes(args: argparse.Namespace) -> tuple[list[int], list[int]]:
    available = discover_dense_classes(args.stats_root, args.weights)
    selected = sorted(set(args.classes)) if args.classes else available
    missing = sorted(set(selected) - set(available))
    if missing:
        raise FileNotFoundError(f"classes lack the requested dense grid: {missing}")
    return selected, selected[args.shard_id :: args.num_shards]


@torch.no_grad()
def projected_block_moments(
    path: Path,
    basis: torch.Tensor,
    batch_size: int,
    seed_block_size: int,
    max_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    array = np.load(path, mmap_mode="r")
    if array.ndim != 4:
        raise ValueError(f"sample array must have shape (N,C,H,W): {path} {array.shape}")
    n = array.shape[0] if max_samples <= 0 else min(array.shape[0], max_samples)
    dimension = int(np.prod(array.shape[1:]))
    if dimension != basis.shape[0]:
        raise ValueError(
            f"sample/basis dimension mismatch: {path} {dimension} vs {basis.shape[0]}"
        )
    n_blocks = math.ceil(n / seed_block_size)
    basis_size = basis.shape[1]
    counts = np.zeros(n_blocks, dtype=np.int32)
    sums = np.zeros((n_blocks, basis_size), dtype=np.float64)
    sums_sq = np.zeros_like(sums)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        host = np.asarray(array[start:end], dtype=np.float32).reshape(
            end - start, dimension
        )
        samples = torch.from_numpy(host).to(device=basis.device, non_blocking=True)
        coefficients = samples @ basis
        first_block = start // seed_block_size
        last_block = (end - 1) // seed_block_size
        for block in range(first_block, last_block + 1):
            global_start = max(start, block * seed_block_size)
            global_end = min(end, (block + 1) * seed_block_size)
            local_start = global_start - start
            local_end = global_end - start
            values = coefficients[local_start:local_end]
            counts[block] += values.shape[0]
            sums[block] += values.sum(dim=0, dtype=torch.float64).cpu().numpy()
            sums_sq[block] += (
                values.square().sum(dim=0, dtype=torch.float64).cpu().numpy()
            )
        del host, samples, coefficients
    if counts.sum() != n or np.any(counts <= 1):
        raise RuntimeError(f"invalid block counts for {path}: {counts}")
    return counts, sums, sums_sq, str(array.dtype)


def allocate(shape: tuple[int, ...], dtype: np.dtype[Any] = np.float32) -> np.ndarray:
    return np.empty(shape, dtype=dtype)


@torch.no_grad()
def analyze_class(
    class_id: int, args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    started = time.time()
    class_dir = args.stats_root / f"class_{class_id}"
    U_c_cpu, S_c_cpu = load_svd(class_dir / "covariance.pt")
    dimension = U_c_cpu.shape[0]
    basis_size = dimension if args.basis_limit <= 0 else min(args.basis_limit, dimension)
    U_c = U_c_cpu[:, :basis_size].to(device=device)
    U_c, column_norms = normalized_columns(U_c)
    lambda_c = S_c_cpu[:basis_size].double().cpu().numpy()

    base_path = args.base_results_root / "per_class" / f"class_{class_id}.npz"
    if not base_path.is_file():
        raise FileNotFoundError(f"missing equation-accuracy base result: {base_path}")
    with np.load(base_path, allow_pickle=False) as base:
        base_weights = np.asarray(base["weights"], dtype=np.float64)
        base_log_h = np.asarray(base["log_h"][:, :basis_size], dtype=np.float64)
        base_lambda_c = np.asarray(base["lambda_c"][:basis_size], dtype=np.float64)
    weights = np.asarray(args.weights, dtype=np.float64)
    missing_weights = [
        float(weight)
        for weight in weights
        if not np.any(np.isclose(base_weights, weight))
    ]
    if missing_weights:
        raise ValueError(
            f"requested weights missing from base result for class {class_id}: {missing_weights}"
        )
    if not np.allclose(lambda_c, base_lambda_c, rtol=1e-5, atol=1e-8):
        raise ValueError(f"conditional eigenvalue mismatch for class {class_id}")

    baseline_index = int(np.flatnonzero(np.isclose(weights, 1.0))[0])
    guided_indices = np.flatnonzero(~np.isclose(weights, 1.0))
    guided_weights = weights[guided_indices]
    n_cp, n_guided = len(CHECKPOINTS), guided_weights.size
    shape = (n_cp, n_guided, basis_size)
    metric_names = (
        "mean_shift_raw",
        "mean_shift_standardized",
        "mean_shift_standardized_se",
        "mean_shift_standardized_ci_low",
        "mean_shift_standardized_ci_high",
        "mean_shift_z",
        "log_variance_ratio",
        "log_variance_ratio_se",
        "log_variance_ratio_ci_low",
        "log_variance_ratio_ci_high",
        "empirical_std_change",
        "empirical_std_change_ci_low",
        "empirical_std_change_ci_high",
        "variance_z",
        "kl_mean",
        "kl_variance",
        "kl_forward",
        "kl_forward_se",
        "kl_symmetric",
        "kl_symmetric_bias_corrected",
        "kl_symmetric_se",
        "kl_symmetric_ci_low",
        "kl_symmetric_ci_high",
        "kl_symmetric_z",
        "wasserstein_normalized",
        "wasserstein_normalized_se",
    )
    arrays = {name: allocate(shape) for name in metric_names}
    arrays["variance_resolved"] = allocate(shape, np.uint8)
    arrays["mean_resolved"] = allocate(shape, np.uint8)
    baseline_mean = allocate((n_cp, basis_size))
    baseline_variance = allocate((n_cp, basis_size))
    n_samples = np.zeros((n_cp, n_guided + 1), dtype=np.int32)
    n_blocks = np.zeros(n_cp, dtype=np.int32)
    source_dtypes: set[str] = set()

    for checkpoint_index, checkpoint in enumerate(CHECKPOINTS):
        baseline_sample_path = sample_path(
            args.stats_root, class_id, float(weights[baseline_index]), checkpoint
        )
        base_counts, base_sum, base_sumsq, dtype = projected_block_moments(
            baseline_sample_path,
            U_c,
            args.batch_size,
            args.seed_block_size,
            args.max_samples,
        )
        source_dtypes.add(dtype)
        n_samples[checkpoint_index, 0] = int(base_counts.sum())
        n_blocks[checkpoint_index] = base_counts.size

        for output_weight_index, record_weight_index in enumerate(guided_indices):
            weight = float(weights[record_weight_index])
            guided_sample_path = sample_path(
                args.stats_root, class_id, weight, checkpoint
            )
            guided_counts, guided_sum, guided_sumsq, dtype = projected_block_moments(
                guided_sample_path,
                U_c,
                args.batch_size,
                args.seed_block_size,
                args.max_samples,
            )
            source_dtypes.add(dtype)
            n_samples[checkpoint_index, output_weight_index + 1] = int(
                guided_counts.sum()
            )
            statistics = effect_statistics_from_blocks(
                base_counts,
                base_sum,
                base_sumsq,
                guided_counts,
                guided_sum,
                guided_sumsq,
            )
            if output_weight_index == 0:
                baseline_mean[checkpoint_index] = statistics["baseline_mean"].astype(
                    np.float32
                )
                baseline_variance[checkpoint_index] = statistics[
                    "baseline_variance"
                ].astype(np.float32)
            for name in metric_names:
                arrays[name][checkpoint_index, output_weight_index] = np.asarray(
                    statistics[name], dtype=np.float32
                )
            arrays["variance_resolved"][checkpoint_index, output_weight_index] = np.asarray(
                statistics["variance_resolved"], dtype=np.uint8
            )
            arrays["mean_resolved"][checkpoint_index, output_weight_index] = np.asarray(
                statistics["mean_resolved"], dtype=np.uint8
            )
            del guided_counts, guided_sum, guided_sumsq, statistics

        del base_counts, base_sum, base_sumsq

    predicted_log_variance_ratio = np.empty(shape, dtype=np.float32)
    predicted_std_change = np.empty(shape, dtype=np.float32)
    for checkpoint_index in range(n_cp):
        for weight_index, weight in enumerate(guided_weights):
            predicted_log = (weight - 1.0) * base_log_h[checkpoint_index]
            predicted_log_variance_ratio[checkpoint_index, weight_index] = predicted_log
            predicted_std_change[checkpoint_index, weight_index] = np.expm1(
                0.5 * predicted_log
            )
    variance_direction_agreement = (
        np.signbit(predicted_log_variance_ratio)
        == np.signbit(arrays["log_variance_ratio"])
    ).astype(np.uint8)
    variance_log_residual = (
        arrays["log_variance_ratio"] - predicted_log_variance_ratio
    ).astype(np.float32)

    output_path = args.output_root / "per_class" / f"class_{class_id}.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.tmp.npz")
    np.savez_compressed(
        temp_path,
        class_id=np.int32(class_id),
        weights=guided_weights,
        formula_gamma=guided_weights - 1.0,
        checkpoints=np.asarray(CHECKPOINTS),
        checkpoint_sigmas=np.asarray([CHECKPOINT_SIGMAS[x] for x in CHECKPOINTS]),
        lambda_c=lambda_c,
        log_h=base_log_h,
        baseline_mean=baseline_mean,
        baseline_variance=baseline_variance,
        predicted_log_variance_ratio=predicted_log_variance_ratio,
        predicted_std_change=predicted_std_change,
        variance_direction_agreement=variance_direction_agreement,
        variance_log_residual=variance_log_residual,
        n_samples=n_samples,
        n_blocks=n_blocks,
        **arrays,
    )
    os.replace(temp_path, output_path)

    record = {
        "class_id": class_id,
        "status": "complete",
        "elapsed_seconds": time.time() - started,
        "dimension": dimension,
        "basis_size": basis_size,
        "weights": guided_weights,
        "formula_gamma": guided_weights - 1.0,
        "checkpoints": list(CHECKPOINTS),
        "n_samples": n_samples,
        "n_blocks": n_blocks,
        "source_dtypes": sorted(source_dtypes),
        "conditional_column_norm_min": float(column_norms.min()),
        "conditional_column_norm_max": float(column_norms.max()),
        "variance_z_summary": finite_summary(arrays["variance_z"]),
        "symmetric_kl_summary": finite_summary(arrays["kl_symmetric"]),
        "output": output_path,
    }
    atomic_json(args.output_root / "status" / f"class_{class_id}.json", record)
    del U_c, U_c_cpu, S_c_cpu, arrays
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def main() -> None:
    args = parse_args()
    selected, shard_classes = choose_classes(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    meta: dict[str, Any] = {
        "command": list(os.sys.argv),
        "all_selected_classes": selected,
        "shard_classes": shard_classes,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "weights": args.weights,
        "guidance_mapping": "stored D_uc+w(D_c-D_uc) = D_c+(w-1)(D_c-D_uc)",
        "checkpoints": {x: CHECKPOINT_SIGMAS[x] for x in CHECKPOINTS},
        "seed_block_size": args.seed_block_size,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "source_hash": sha256_files(
            [HERE / "common.py", HERE / "effect_common.py", HERE / "effect_analyze.py"]
        ),
        "started_unix": time.time(),
    }
    atomic_json(
        args.output_root / "manifests" / f"compute_shard_{args.shard_id:03d}.json",
        meta,
    )

    records: list[dict[str, Any]] = []
    for class_id in shard_classes:
        output = args.output_root / "per_class" / f"class_{class_id}.npz"
        status = args.output_root / "status" / f"class_{class_id}.json"
        if output.is_file() and status.is_file() and not args.overwrite:
            records.append(json.loads(status.read_text()))
            print(f"[skip] class {class_id}", flush=True)
            continue
        print(f"[start] class {class_id}", flush=True)
        record = analyze_class(class_id, args, device)
        records.append(record)
        print(f"[done] class {class_id} in {record['elapsed_seconds']:.1f}s", flush=True)

    meta["finished_unix"] = time.time()
    meta["records"] = records
    atomic_json(
        args.output_root / "manifests" / f"compute_shard_{args.shard_id:03d}.json",
        meta,
    )


if __name__ == "__main__":
    main()
