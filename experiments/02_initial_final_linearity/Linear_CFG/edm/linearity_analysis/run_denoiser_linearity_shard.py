#!/usr/bin/env python3
"""Measure paper-style denoiser linearity for top class eigenvectors."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch

from common import (
    DEFAULT_NUM_STEPS,
    DEFAULT_RHO,
    DEFAULT_SIGMA_MAX,
    DEFAULT_SIGMA_MIN,
    build_sigma_schedule,
    config_hash,
    discover_classes,
    load_or_cache_basis,
    make_latents,
    parse_classes,
    save_json,
    save_npz,
)
from denoiser_linearity_common import projected_linearity_metrics
from run_shard import DEFAULT_MODEL_PATH, DEFAULT_RESULTS_ROOT, DEFAULT_STATS_ROOT, load_model


EXPERIMENT_DIRNAME = "denoiser_linearity"


def resolve_shard_id(args: argparse.Namespace) -> int:
    if args.shard_id is not None:
        return int(args.shard_id)
    if args.shard_id_env:
        value = os.environ.get(args.shard_id_env)
        if value is None:
            raise RuntimeError(f"environment variable {args.shard_id_env} is unset")
        return int(value)
    return 0


def experiment_config(args: argparse.Namespace, classes: Sequence[int]) -> Dict[str, Any]:
    return {
        "experiment": "paper_style_top_eigenvector_denoiser_linearity",
        "reference": (
            "Understanding Generalizability of Diffusion Models Requires Rethinking "
            "the Hidden Gaussian Structure, Section 3.1, Eq. 11-12, Figure 1"
        ),
        "model_path": str(args.model_path.resolve()),
        "stats_root": str(args.stats_root.resolve()),
        "classes": [int(item) for item in classes],
        "n_pairs": int(args.n_pairs),
        "n_unique_seeds": int(2 * args.n_pairs),
        "seed_start": int(args.seed_start),
        "seed_end_inclusive": int(args.seed_start + 2 * args.n_pairs - 1),
        "pairing": "consecutive disjoint seed pairs",
        "alpha": float(args.alpha),
        "beta": float(args.beta),
        "alpha_squared_plus_beta_squared": float(args.alpha**2 + args.beta**2),
        "top_k": int(args.top_k),
        "pair_batch_size": int(args.pair_batch_size),
        "num_steps": int(args.num_steps),
        "sigma_min": float(args.sigma_min),
        "sigma_max": float(args.sigma_max),
        "rho": float(args.rho),
        "sampler": "deterministic EDM Heun, no churn, conditional w=1",
        "input_distribution": "paired states on real conditional EDM sampling trajectories",
        "primary_projected_metric": "cosine across independent pairs per step and eigenvector",
        "literal_scalar_cosine_analogue": "sign agreement",
        "paper_exact_full_metric": "mean per-pair full-image cosine similarity",
        "verify_against_existing_trajectory": bool(args.verify_existing),
    }


def class_dir(output_root: Path, class_idx: int) -> Path:
    return output_root / "per_class" / f"class_{class_idx:03d}"


def completed(path: Path, expected_hash: str) -> bool:
    marker = path / "complete.json"
    if not marker.is_file():
        return False
    with marker.open("r", encoding="utf-8") as handle:
        return json.load(handle).get("config_hash") == expected_hash


def project_raw(x: torch.Tensor, u_top: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1) @ u_top


def full_pair_scores(
    mixed: torch.Tensor, linear_combo: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    target = mixed.reshape(mixed.shape[0], -1)
    predicted = linear_combo.reshape(linear_combo.shape[0], -1)
    dot = torch.sum(target * predicted, dim=1)
    denominator = torch.sqrt(
        torch.sum(target**2, dim=1) * torch.sum(predicted**2, dim=1)
    ).clamp_min(1e-24)
    cosine = dot / denominator
    nmse = torch.sum((predicted - target) ** 2, dim=1) / torch.sum(
        target**2, dim=1
    ).clamp_min(1e-24)
    return cosine, nmse


@torch.no_grad()
def generate_class_linearity(
    net: torch.nn.Module,
    class_idx: int,
    paired_seeds: np.ndarray,
    sigmas: np.ndarray,
    u_top_np: np.ndarray,
    alpha: float,
    beta: float,
    pair_batch_size: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    n_pairs = int(paired_seeds.shape[0])
    num_steps = int(sigmas.size - 1)
    top_k = int(u_top_np.shape[1])
    actual_coeff = np.empty((n_pairs, 2, num_steps, top_k), dtype=np.float32)
    mixed_coeff = np.empty((n_pairs, num_steps, top_k), dtype=np.float32)
    linear_coeff = np.empty((n_pairs, num_steps, top_k), dtype=np.float32)
    full_cosine = np.empty((n_pairs, num_steps), dtype=np.float32)
    full_nmse = np.empty((n_pairs, num_steps), dtype=np.float32)

    u_top = torch.from_numpy(u_top_np).to(device=device, dtype=torch.float64)
    label_dim = int(getattr(net, "label_dim", 0))
    if label_dim and not (0 <= class_idx < label_dim):
        raise ValueError(f"class {class_idx} is outside model label_dim={label_dim}")

    for start in range(0, n_pairs, pair_batch_size):
        stop = min(start + pair_batch_size, n_pairs)
        batch_pairs = stop - start
        flat_seeds = paired_seeds[start:stop].reshape(-1)
        latents = make_latents(flat_seeds).to(device=device, dtype=torch.float64)
        x = latents * float(sigmas[0])
        if label_dim:
            labels = torch.zeros((2 * batch_pairs, label_dim), device=device, dtype=torch.float32)
            labels[:, class_idx] = 1.0
            mixed_labels = labels[:batch_pairs]
        else:
            labels = None
            mixed_labels = None

        for step in range(num_steps):
            sigma_cur = float(sigmas[step])
            sigma_next = float(sigmas[step + 1])
            delta = sigma_next - sigma_cur
            sigma_tensor = torch.as_tensor(sigma_cur, device=device, dtype=torch.float64)

            denoised = net(x.to(torch.float32), sigma_tensor, labels).to(torch.float64)
            x_pair = x.reshape(batch_pairs, 2, *x.shape[1:])
            denoised_pair = denoised.reshape(batch_pairs, 2, *denoised.shape[1:])
            mixed_x = alpha * x_pair[:, 0] + beta * x_pair[:, 1]
            denoised_mixed = net(
                mixed_x.to(torch.float32), sigma_tensor, mixed_labels
            ).to(torch.float64)
            denoised_linear = alpha * denoised_pair[:, 0] + beta * denoised_pair[:, 1]

            actual_projection = project_raw(denoised, u_top).reshape(batch_pairs, 2, top_k)
            mixed_projection = project_raw(denoised_mixed, u_top)
            linear_projection = project_raw(denoised_linear, u_top)
            pair_cosine, pair_nmse = full_pair_scores(denoised_mixed, denoised_linear)
            actual_coeff[start:stop, :, step, :] = actual_projection.cpu().numpy().astype(np.float32)
            mixed_coeff[start:stop, step, :] = mixed_projection.cpu().numpy().astype(np.float32)
            linear_coeff[start:stop, step, :] = linear_projection.cpu().numpy().astype(np.float32)
            full_cosine[start:stop, step] = pair_cosine.cpu().numpy().astype(np.float32)
            full_nmse[start:stop, step] = pair_nmse.cpu().numpy().astype(np.float32)

            drift = (x - denoised) / sigma_cur
            proposal = x + delta * drift
            if step < num_steps - 1:
                sigma_next_tensor = torch.as_tensor(
                    sigma_next, device=device, dtype=torch.float64
                )
                denoised_next = net(
                    proposal.to(torch.float32), sigma_next_tensor, labels
                ).to(torch.float64)
                drift_next = (proposal - denoised_next) / sigma_next
                x = x + 0.5 * delta * (drift + drift_next)
            else:
                x = proposal

        print(
            f"    class={class_idx:03d} pairs={stop:4d}/{n_pairs} "
            f"gpu={torch.cuda.current_device() if device.type == 'cuda' else 'cpu'}",
            flush=True,
        )
        del latents, x, labels, mixed_labels
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "seed_x1": paired_seeds[:, 0].astype(np.int64),
        "seed_x2": paired_seeds[:, 1].astype(np.int64),
        "sigma": sigmas[:-1].astype(np.float64),
        "denoised_x1_coeff": actual_coeff[:, 0],
        "denoised_x2_coeff": actual_coeff[:, 1],
        "denoised_mixed_coeff": mixed_coeff,
        "denoised_linear_combo_coeff": linear_coeff,
        "full_pair_cosine": full_cosine,
        "full_pair_nmse": full_nmse,
    }


def verify_existing(
    results_root: Path,
    class_idx: int,
    paired_seeds: np.ndarray,
    actual_x1: np.ndarray,
    actual_x2: np.ndarray,
    mean_projection: np.ndarray,
    tolerance: float,
) -> Dict[str, float]:
    path = (
        results_root
        / "_shared"
        / "per_class"
        / f"class_{class_idx:03d}"
        / "trajectory_coefficients.npz"
    )
    if not path.is_file():
        raise FileNotFoundError(f"verification needs existing trajectory: {path}")
    with np.load(path, allow_pickle=False) as data:
        stored_seeds = data["seed"].astype(np.int64)
        stored = data["model_denoised_coeff"].astype(np.float64)
    requested_seeds = paired_seeds.reshape(-1)
    if not np.array_equal(stored_seeds[: requested_seeds.size], requested_seeds):
        lookup = {int(seed): index for index, seed in enumerate(stored_seeds)}
        try:
            indices = np.asarray([lookup[int(seed)] for seed in requested_seeds])
        except KeyError as error:
            raise RuntimeError(f"seed {error.args[0]} is absent from {path}") from error
        stored = stored[indices]
    else:
        stored = stored[: requested_seeds.size]
    raw = np.stack((actual_x1, actual_x2), axis=1).reshape(stored.shape)
    regenerated = raw.astype(np.float64) - mean_projection.reshape(1, 1, -1)
    residual = regenerated - stored
    max_abs = float(np.max(np.abs(residual)))
    nrmse = float(
        np.sqrt(np.mean(residual**2)) / max(np.sqrt(np.mean(stored**2)), 1e-12)
    )
    if max_abs > tolerance:
        raise RuntimeError(
            f"class {class_idx}: regenerated trajectory max_abs={max_abs:.3g} "
            f"exceeds tolerance={tolerance:.3g}"
        )
    return {"max_abs": max_abs, "nrmse": nrmse, "tolerance": float(tolerance)}


def save_class(
    output_path: Path,
    class_idx: int,
    config: Dict[str, Any],
    config_sha: str,
    raw: Dict[str, np.ndarray],
    verification: Dict[str, float] | None,
) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    metrics = projected_linearity_metrics(
        raw["denoised_mixed_coeff"],
        raw["denoised_linear_combo_coeff"],
        raw["full_pair_cosine"],
        raw["full_pair_nmse"],
    )
    save_npz(output_path / "pair_coefficients.npz", **raw)
    save_npz(output_path / "metrics.npz", **metrics)
    metadata = {
        "class_idx": int(class_idx),
        "config": config,
        "config_hash": config_sha,
        "n_pairs": int(raw["seed_x1"].size),
        "verification": verification,
        "metric_note": (
            "projected_cosine is a cosine across the pair axis for each step/rank; "
            "full_cosine is the paper-exact mean of per-pair image-space cosines"
        ),
    }
    save_json(output_path / "metadata.json", metadata)
    save_json(
        output_path / "complete.json",
        {"class_idx": int(class_idx), "config_hash": config_sha, "complete": True},
    )


def run(args: argparse.Namespace) -> int:
    available = discover_classes(args.stats_root)
    classes = parse_classes(args.classes, available)
    if not classes:
        raise RuntimeError("no classes selected")
    shard_id = resolve_shard_id(args)
    if not 0 <= shard_id < args.num_shards:
        raise ValueError(f"shard_id={shard_id} outside [0,{args.num_shards})")
    shard_classes = classes[shard_id :: args.num_shards]
    config = experiment_config(args, classes)
    config_sha = config_hash(config)
    output_root = args.results_root / EXPERIMENT_DIRNAME
    output_root.mkdir(parents=True, exist_ok=True)
    config_path = output_root / "experiment_config.json"
    if config_path.is_file() and not args.overwrite:
        with config_path.open("r", encoding="utf-8") as handle:
            previous = json.load(handle)
        if previous.get("config_hash") not in (None, config_sha):
            raise RuntimeError(
                f"{config_path} belongs to config {previous['config_hash'][:12]}"
            )
    save_json(config_path, {**config, "config_hash": config_sha})

    seeds = np.arange(args.seed_start, args.seed_start + 2 * args.n_pairs, dtype=np.int64)
    paired_seeds = seeds.reshape(args.n_pairs, 2)
    sigmas = build_sigma_schedule(args.num_steps, args.sigma_min, args.sigma_max, args.rho)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.cuda.set_device(device)
    net = load_model(args.model_path, device)
    print(
        f"[shard {shard_id}/{args.num_shards}] classes={shard_classes} "
        f"pairs={args.n_pairs} config={config_sha[:12]}",
        flush=True,
    )

    for position, class_idx in enumerate(shard_classes, start=1):
        started = time.time()
        output_path = class_dir(output_root, class_idx)
        if completed(output_path, config_sha) and not args.overwrite:
            print(f"[skip] class={class_idx:03d} already complete", flush=True)
            continue
        marker = output_path / "complete.json"
        if marker.is_file() and not args.overwrite:
            with marker.open("r", encoding="utf-8") as handle:
                stale = json.load(handle).get("config_hash")
            raise RuntimeError(f"{marker} belongs to config {str(stale)[:12]}")
        print(f"[class {position}/{len(shard_classes)}] class={class_idx:03d}", flush=True)
        u_top, _, mu, _ = load_or_cache_basis(
            class_idx,
            args.stats_root,
            args.results_root / "_shared" / "basis_cache",
            args.top_k,
        )
        raw = generate_class_linearity(
            net,
            class_idx,
            paired_seeds,
            sigmas,
            u_top,
            args.alpha,
            args.beta,
            args.pair_batch_size,
            device,
        )
        verification = None
        if args.verify_existing:
            verification = verify_existing(
                args.results_root,
                class_idx,
                paired_seeds,
                raw["denoised_x1_coeff"],
                raw["denoised_x2_coeff"],
                mu.astype(np.float64) @ u_top.astype(np.float64),
                args.verification_tolerance,
            )
            print(
                f"    verify max_abs={verification['max_abs']:.3g} "
                f"nrmse={verification['nrmse']:.3g}",
                flush=True,
            )
        save_class(output_path, class_idx, config, config_sha, raw, verification)
        print(f"[done] class={class_idx:03d} elapsed={time.time() - started:.1f}s", flush=True)
        del raw, u_top, mu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--stats-root", type=Path, default=DEFAULT_STATS_ROOT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--classes", nargs="*", default=None)
    parser.add_argument("--n-pairs", type=int, default=512)
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument("--alpha", type=float, default=1.0 / math.sqrt(2.0))
    parser.add_argument("--beta", type=float, default=1.0 / math.sqrt(2.0))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--pair-batch-size", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--sigma-min", type=float, default=DEFAULT_SIGMA_MIN)
    parser.add_argument("--sigma-max", type=float, default=DEFAULT_SIGMA_MAX)
    parser.add_argument("--rho", type=float, default=DEFAULT_RHO)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=None)
    parser.add_argument("--shard-id-env", type=str, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verification-tolerance", type=float, default=2e-3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.n_pairs < 2:
        parser.error("--n-pairs must be at least 2")
    if args.pair_batch_size < 1:
        parser.error("--pair-batch-size must be positive")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.num_shards < 1:
        parser.error("--num-shards must be positive")
    if not math.isclose(args.alpha**2 + args.beta**2, 1.0, rel_tol=0.0, abs_tol=1e-8):
        parser.error("--alpha and --beta must satisfy alpha^2 + beta^2 = 1")
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
