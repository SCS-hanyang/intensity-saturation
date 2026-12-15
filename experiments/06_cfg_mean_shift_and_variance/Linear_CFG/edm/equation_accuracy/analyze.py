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
    SIGMA_T,
    STATS_ROOT,
    atomic_json,
    discover_dense_classes,
    load_mean,
    load_svd,
    log_h,
    normalized_columns,
    sample_path,
    sha256_files,
)


HERE = Path('/path/to/workspace/Linear_CFG/edm/equation_accuracy/analyze.py').parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Project dense-panel CFG samples onto every conditional covariance eigenvector.",
    )
    parser.add_argument("--stats-root", type=Path, default=STATS_ROOT)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--classes", type=int, nargs="*")
    parser.add_argument("--weights", type=float, nargs="+", default=list(DENSE_WEIGHTS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--operator-block", type=int, default=256)
    parser.add_argument("--seed-block-size", type=int, default=100)
    parser.add_argument("--top-detail", type=int, default=10)
    parser.add_argument("--basis-limit", type=int, default=0, help="0 uses all saved eigenvectors")
    parser.add_argument("--max-samples", type=int, default=0, help="0 uses every sample")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if 1.0 not in args.weights:
        parser.error("weights must include the pure-conditional baseline w=1")
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        parser.error("shard-id must lie in [0,num-shards)")
    if args.top_detail <= 0 or args.batch_size <= 0 or args.seed_block_size <= 0:
        parser.error("top-detail, batch-size, and seed-block-size must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested and is unavailable")
    return args


def choose_classes(args: argparse.Namespace) -> tuple[list[int], list[int]]:
    available = discover_dense_classes(args.stats_root, args.weights)
    selected = sorted(set(args.classes)) if args.classes else available
    missing = sorted(set(selected) - set(available))
    if missing:
        raise FileNotFoundError(f"classes lack the requested dense grid: {missing}")
    shard = selected[args.shard_id :: args.num_shards]
    return selected, shard


@torch.no_grad()
def projected_unconditional_diagonal(
    U_uc: torch.Tensor,
    S_uc: torch.Tensor,
    U_c: torch.Tensor,
    block_size: int,
    top_detail: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    k = U_c.shape[1]
    diagonal = torch.empty(k, dtype=torch.float64, device="cpu")
    top_overlap: torch.Tensor | None = None
    parseval_top: torch.Tensor | None = None
    for start in range(0, k, block_size):
        end = min(k, start + block_size)
        overlap = U_uc.T @ U_c[:, start:end]
        values = (S_uc.unsqueeze(1) * overlap.square()).sum(dim=0)
        diagonal[start:end] = values.double().cpu()
        if start == 0:
            keep = min(top_detail, end)
            top_overlap = overlap[:, :keep].clone()
            parseval_top = overlap[:, :keep].square().sum(dim=0)
        del overlap, values
    if top_overlap is None or parseval_top is None:
        raise RuntimeError("failed to compute top overlap")
    keep = top_overlap.shape[1]
    action = U_uc @ (S_uc.unsqueeze(1) * top_overlap)
    rayleigh = torch.as_tensor(diagonal[:keep].numpy(), device=U_c.device, dtype=U_c.dtype)
    residual = action - U_c[:, :keep] * rayleigh.unsqueeze(0)
    leakage = (
        torch.linalg.vector_norm(residual, dim=0)
        / torch.linalg.vector_norm(action, dim=0).clamp_min(torch.finfo(action.dtype).eps)
    )
    diagnostics = {
        "top_parseval_min": float(parseval_top.min()),
        "top_parseval_max": float(parseval_top.max()),
        "top_leakage_mean": float(leakage.mean()),
        "top_leakage_max": float(leakage.max()),
    }
    return diagonal.numpy(), leakage.double().cpu().numpy(), diagnostics


@torch.no_grad()
def sample_moments(
    path: Path,
    basis: torch.Tensor,
    batch_size: int,
    max_samples: int,
    seed_block_size: int,
    top_detail: int,
) -> dict[str, np.ndarray | int | str]:
    array = np.load(path, mmap_mode="r")
    if array.ndim != 4:
        raise ValueError(f"sample array must have shape (N,C,H,W): {path} {array.shape}")
    n = array.shape[0] if max_samples <= 0 else min(array.shape[0], max_samples)
    d = int(np.prod(array.shape[1:]))
    if d != basis.shape[0]:
        raise ValueError(f"sample/basis dimension mismatch: {path} {d} vs {basis.shape[0]}")
    k = basis.shape[1]
    top = min(top_detail, k)
    n_blocks = math.ceil(n / seed_block_size)
    counts = np.zeros(n_blocks, dtype=np.int64)
    block_sum = np.zeros((n_blocks, top), dtype=np.float64)
    block_sumsq = np.zeros((n_blocks, top), dtype=np.float64)
    total_sum = torch.zeros(k, dtype=torch.float64, device=basis.device)
    total_sumsq = torch.zeros(k, dtype=torch.float64, device=basis.device)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        host = np.asarray(array[start:end], dtype=np.float32).reshape(end - start, d)
        x = torch.from_numpy(host).to(device=basis.device, non_blocking=True)
        coefficients = x @ basis
        total_sum += coefficients.sum(dim=0, dtype=torch.float64)
        total_sumsq += coefficients.square().sum(dim=0, dtype=torch.float64)
        top_values = coefficients[:, :top].double().cpu().numpy()
        first_block = start // seed_block_size
        last_block = (end - 1) // seed_block_size
        for block in range(first_block, last_block + 1):
            global_a = max(start, block * seed_block_size)
            global_b = min(end, (block + 1) * seed_block_size)
            local_a, local_b = global_a - start, global_b - start
            values = top_values[local_a:local_b]
            counts[block] += values.shape[0]
            block_sum[block] += values.sum(axis=0)
            block_sumsq[block] += np.square(values).sum(axis=0)
        del x, coefficients, top_values, host

    mean = (total_sum / n).cpu().numpy()
    numerator = total_sumsq.cpu().numpy() - n * np.square(mean)
    variance = np.maximum(numerator / max(n - 1, 1), 0.0)
    return {
        "n": n,
        "source_dtype": str(array.dtype),
        "mean": mean,
        "variance": variance,
        "block_counts": counts,
        "block_sum": block_sum,
        "block_sumsq": block_sumsq,
    }


@torch.no_grad()
def analyze_class(
    class_id: int,
    args: argparse.Namespace,
    device: torch.device,
    U_uc: torch.Tensor,
    S_uc: torch.Tensor,
    mu_uc: torch.Tensor,
) -> dict[str, Any]:
    started = time.time()
    class_dir = args.stats_root / f"class_{class_id}"
    U_c_cpu, S_c_cpu = load_svd(class_dir / "covariance.pt")
    mu_c_cpu = load_mean(class_dir / "mean.pt")
    dimension = U_c_cpu.shape[0]
    basis_size = dimension if args.basis_limit <= 0 else min(args.basis_limit, dimension)
    if U_c_cpu.shape[0] != U_uc.shape[0] or mu_c_cpu.numel() != dimension:
        raise ValueError(f"class {class_id}: incompatible covariance/mean dimensions")
    U_c = U_c_cpu[:, :basis_size].to(device=device)
    U_c, c_norms = normalized_columns(U_c)
    S_c = S_c_cpu[:basis_size].double().cpu().numpy()
    top = min(args.top_detail, basis_size)

    lambda_uc, leakage_top, operator_diag = projected_unconditional_diagonal(
        U_uc, S_uc, U_c, args.operator_block, top
    )
    delta = (mu_c_cpu - mu_uc.cpu()).to(device=device)
    delta_pc = (U_c.T @ delta).double().cpu().numpy()

    weights = np.asarray(args.weights, dtype=np.float64)
    n_cp, n_w = len(CHECKPOINTS), len(weights)
    means = np.empty((n_cp, n_w, basis_size), dtype=np.float32)
    variances = np.empty_like(means)
    n_blocks_max = math.ceil((args.max_samples if args.max_samples > 0 else 10000) / args.seed_block_size)
    block_counts = np.zeros((n_cp, n_w, n_blocks_max), dtype=np.int32)
    block_sum = np.zeros((n_cp, n_w, n_blocks_max, top), dtype=np.float64)
    block_sumsq = np.zeros_like(block_sum)
    n_samples = np.zeros((n_cp, n_w), dtype=np.int32)
    source_dtypes: set[str] = set()

    for cp_index, checkpoint in enumerate(CHECKPOINTS):
        for weight_index, weight in enumerate(weights):
            path = sample_path(args.stats_root, class_id, float(weight), checkpoint)
            moments = sample_moments(
                path, U_c, args.batch_size, args.max_samples, args.seed_block_size, top
            )
            means[cp_index, weight_index] = np.asarray(moments["mean"], dtype=np.float32)
            variances[cp_index, weight_index] = np.asarray(moments["variance"], dtype=np.float32)
            counts = np.asarray(moments["block_counts"], dtype=np.int32)
            blocks = counts.size
            block_counts[cp_index, weight_index, :blocks] = counts
            block_sum[cp_index, weight_index, :blocks] = np.asarray(moments["block_sum"])
            block_sumsq[cp_index, weight_index, :blocks] = np.asarray(moments["block_sumsq"])
            n_samples[cp_index, weight_index] = int(moments["n"])
            source_dtypes.add(str(moments["source_dtype"]))

    log_h_values = np.stack([log_h(S_c, lambda_uc, CHECKPOINT_SIGMAS[cp]) for cp in CHECKPOINTS])
    output_path = args.results_root / "per_class" / f"class_{class_id}.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.tmp.npz")
    np.savez_compressed(
        temp_path,
        class_id=np.int32(class_id),
        weights=weights,
        formula_gamma=weights - 1.0,
        checkpoints=np.asarray(CHECKPOINTS),
        checkpoint_sigmas=np.asarray([CHECKPOINT_SIGMAS[x] for x in CHECKPOINTS]),
        sigma_t=np.float64(SIGMA_T),
        lambda_c=S_c,
        lambda_uc_projected=lambda_uc,
        log_h=log_h_values,
        delta_pc=delta_pc,
        leakage_top=leakage_top,
        empirical_mean=means,
        empirical_variance=variances,
        block_counts=block_counts,
        block_sum=block_sum,
        block_sumsq=block_sumsq,
        n_samples=n_samples,
    )
    os.replace(temp_path, output_path)
    record = {
        "class_id": class_id,
        "status": "complete",
        "elapsed_seconds": time.time() - started,
        "dimension": dimension,
        "basis_size": basis_size,
        "top_detail": top,
        "weights": weights,
        "formula_gamma": weights - 1.0,
        "checkpoints": list(CHECKPOINTS),
        "n_samples": n_samples,
        "source_dtypes": sorted(source_dtypes),
        "conditional_column_norm_min": float(c_norms.min()),
        "conditional_column_norm_max": float(c_norms.max()),
        "operator_diagnostics": operator_diag,
        "output": output_path,
    }
    atomic_json(args.results_root / "status" / f"class_{class_id}.json", record)
    del U_c, U_c_cpu, S_c_cpu, mu_c_cpu, delta
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def main() -> None:
    args = parse_args()
    selected, shard_classes = choose_classes(args)
    args.results_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True

    U_uc_cpu, S_uc_cpu = load_svd(args.stats_root / "uncond" / "covariance.pt")
    mu_uc = load_mean(args.stats_root / "uncond" / "mean.pt")
    U_uc = U_uc_cpu.to(device=device)
    U_uc, uc_norms = normalized_columns(U_uc)
    S_uc = S_uc_cpu.to(device=device)
    del U_uc_cpu, S_uc_cpu

    meta = {
        "command": list(os.sys.argv),
        "all_selected_classes": selected,
        "shard_classes": shard_classes,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "weights": args.weights,
        "formula_gamma": [w - 1.0 for w in args.weights],
        "guidance_mapping": "stored D_uc+w(D_c-D_uc) = D_c+(w-1)(D_c-D_uc)",
        "checkpoints": {x: CHECKPOINT_SIGMAS[x] for x in CHECKPOINTS},
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "unconditional_column_norm_min": float(uc_norms.min()),
        "unconditional_column_norm_max": float(uc_norms.max()),
        "source_hash": sha256_files([HERE / "common.py", HERE / "analyze.py"]),
        "started_unix": time.time(),
    }
    atomic_json(args.results_root / "manifests" / f"compute_shard_{args.shard_id:03d}.json", meta)

    records: list[dict[str, Any]] = []
    for class_id in shard_classes:
        output = args.results_root / "per_class" / f"class_{class_id}.npz"
        status = args.results_root / "status" / f"class_{class_id}.json"
        if output.is_file() and status.is_file() and not args.overwrite:
            records.append(json.loads(status.read_text()))
            print(f"[skip] class {class_id}", flush=True)
            continue
        print(f"[start] class {class_id}", flush=True)
        record = analyze_class(class_id, args, device, U_uc, S_uc, mu_uc)
        records.append(record)
        print(f"[done] class {class_id} in {record['elapsed_seconds']:.1f}s", flush=True)

    meta["finished_unix"] = time.time()
    meta["records"] = records
    atomic_json(args.results_root / "manifests" / f"compute_shard_{args.shard_id:03d}.json", meta)


if __name__ == "__main__":
    main()

