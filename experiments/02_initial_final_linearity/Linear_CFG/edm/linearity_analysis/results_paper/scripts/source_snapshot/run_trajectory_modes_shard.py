#!/usr/bin/env python3
"""Generate only step-resolved EDM state coefficients for a wider PCA basis.

This is a storage- and projection-efficient companion to run_shard.py for
analyses that require R^2 trajectories but not denoiser-projection diagnostics.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/run_trajectory_modes_shard.py').parent
EDM_ROOT = SCRIPT_DIR.parent
if str(EDM_ROOT) not in sys.path:
    sys.path.insert(0, str(EDM_ROOT))

from common import (  # noqa: E402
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
    project_centered,
    save_json,
    save_npz,
)
from run_shard import DEFAULT_MODEL_PATH, DEFAULT_STATS_ROOT, load_model


DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results" / "wide_mode_trajectories_top50"


def resolve_shard_id(args: argparse.Namespace) -> int:
    if args.shard_id is not None:
        return int(args.shard_id)
    if args.shard_id_env:
        value = os.environ.get(args.shard_id_env)
        if value is None:
            raise RuntimeError(f"environment variable {args.shard_id_env} is unset")
        return int(value)
    return 0


def experiment_config(args: argparse.Namespace, classes: Sequence[int]) -> dict[str, Any]:
    return {
        "experiment": "wide_mode_step_resolved_edm_state_coefficients",
        "model_path": str(args.model_path.resolve()),
        "stats_root": str(args.stats_root.resolve()),
        "classes": [int(item) for item in classes],
        "n_samples": int(args.n_samples),
        "seed_start": int(args.seed_start),
        "seed_end_inclusive": int(args.seed_start + args.n_samples - 1),
        "top_k": int(args.top_k),
        "batch_size": int(args.batch_size),
        "num_steps": int(args.num_steps),
        "sigma_min": float(args.sigma_min),
        "sigma_max": float(args.sigma_max),
        "rho": float(args.rho),
        "sampler": "deterministic EDM Heun, no churn, conditional w=1",
        "saved_quantities": "state coefficients only",
    }


@torch.no_grad()
def generate_state_coefficients(
    net: torch.nn.Module,
    class_idx: int,
    seeds: np.ndarray,
    sigmas: np.ndarray,
    u_top_np: np.ndarray,
    mu_np: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    n_samples = int(seeds.size)
    num_steps = int(sigmas.size - 1)
    top_k = int(u_top_np.shape[1])
    state = np.empty((n_samples, num_steps + 1, top_k), dtype=np.float32)
    u_top = torch.from_numpy(u_top_np).to(device=device, dtype=torch.float64)
    mu = torch.from_numpy(mu_np).to(device=device, dtype=torch.float64)
    label_dim = int(getattr(net, "label_dim", 0))

    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)
        latents = make_latents(seeds[start:stop]).to(device=device, dtype=torch.float64)
        x = latents * float(sigmas[0])
        labels = None
        if label_dim:
            labels = torch.zeros(
                (stop - start, label_dim), device=device, dtype=torch.float32
            )
            labels[:, class_idx] = 1.0
        state[start:stop, 0] = (
            project_centered(x, mu, u_top).cpu().numpy().astype(np.float32)
        )
        for step in range(num_steps):
            sigma_cur = float(sigmas[step])
            sigma_next = float(sigmas[step + 1])
            delta = sigma_next - sigma_cur
            denoised = net(
                x.to(torch.float32),
                torch.as_tensor(sigma_cur, device=device, dtype=torch.float64),
                labels,
            ).to(torch.float64)
            drift = (x - denoised) / sigma_cur
            proposal = x + delta * drift
            if step < num_steps - 1:
                denoised_next = net(
                    proposal.to(torch.float32),
                    torch.as_tensor(sigma_next, device=device, dtype=torch.float64),
                    labels,
                ).to(torch.float64)
                drift_next = (proposal - denoised_next) / sigma_next
                x = x + 0.5 * delta * (drift + drift_next)
            else:
                x = proposal
            state[start:stop, step + 1] = (
                project_centered(x, mu, u_top).cpu().numpy().astype(np.float32)
            )
        print(
            f"    class={class_idx:03d} samples={stop:4d}/{n_samples} "
            f"gpu={torch.cuda.current_device()}",
            flush=True,
        )
        del latents, x, labels
        torch.cuda.empty_cache()
    return state


def run(args: argparse.Namespace) -> int:
    available = discover_classes(args.stats_root)
    classes = parse_classes(args.classes, available)
    shard_id = resolve_shard_id(args)
    if not 0 <= shard_id < args.num_shards:
        raise ValueError(f"shard_id={shard_id} outside [0,{args.num_shards})")
    shard_classes = classes[shard_id :: args.num_shards]
    config = experiment_config(args, classes)
    config_sha = config_hash(config)
    args.results_root.mkdir(parents=True, exist_ok=True)
    config_path = args.results_root / "experiment_config.json"
    if config_path.is_file():
        existing = __import__("json").loads(config_path.read_text())
        if existing.get("config_hash") != config_sha:
            raise RuntimeError(f"config mismatch in {config_path}")
    save_json(config_path, {**config, "config_hash": config_sha})
    sigmas = build_sigma_schedule(
        args.num_steps, args.sigma_min, args.sigma_max, args.rho
    )
    seeds = np.arange(args.seed_start, args.seed_start + args.n_samples, dtype=np.int64)
    device = torch.device(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(device)
    net = load_model(args.model_path, device)
    print(
        f"[shard {shard_id}/{args.num_shards}] classes={shard_classes} "
        f"samples={args.n_samples} top_k={args.top_k} config={config_sha[:12]}",
        flush=True,
    )

    for position, class_idx in enumerate(shard_classes, start=1):
        class_root = (
            args.results_root / "_shared" / "per_class" / f"class_{class_idx:03d}"
        )
        marker = class_root / "complete.json"
        if marker.is_file():
            completed = __import__("json").loads(marker.read_text())
            if completed.get("config_hash") == config_sha:
                print(f"[skip] class={class_idx:03d} already complete", flush=True)
                continue
            raise RuntimeError(f"config mismatch in {marker}")
        started = time.time()
        print(
            f"[class {position}/{len(shard_classes)}] class={class_idx:03d}",
            flush=True,
        )
        u_top, eigenvalues, mu, basis_info = load_or_cache_basis(
            class_idx,
            args.stats_root,
            args.results_root / "_shared" / "basis_cache",
            args.top_k,
        )
        state = generate_state_coefficients(
            net,
            class_idx,
            seeds,
            sigmas,
            u_top,
            mu,
            args.batch_size,
            device,
        )
        class_root.mkdir(parents=True, exist_ok=True)
        save_npz(
            class_root / "trajectory_coefficients.npz",
            seed=seeds,
            sigma=sigmas,
            state_coeff=state,
        )
        save_npz(
            class_root / "basis.npz",
            eigenvalues=eigenvalues.astype(np.float64),
            mean_projection=(mu.astype(np.float64) @ u_top.astype(np.float64)),
        )
        metadata = {
            "class_idx": int(class_idx),
            "config": config,
            "config_hash": config_sha,
            "basis": basis_info,
            "n_samples": int(args.n_samples),
            "top_k": int(args.top_k),
            "elapsed_seconds": float(time.time() - started),
        }
        save_json(class_root / "metadata.json", metadata)
        save_json(
            marker,
            {"class_idx": int(class_idx), "config_hash": config_sha, "complete": True},
        )
        print(
            f"[done] class={class_idx:03d} elapsed={time.time() - started:.1f}s",
            flush=True,
        )
        del state, u_top, eigenvalues, mu
        gc.collect()
        torch.cuda.empty_cache()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--stats-root", type=Path, default=DEFAULT_STATS_ROOT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--classes", nargs="*", default=None)
    parser.add_argument("--n-samples", type=int, default=1024)
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--sigma-min", type=float, default=DEFAULT_SIGMA_MIN)
    parser.add_argument("--sigma-max", type=float, default=DEFAULT_SIGMA_MAX)
    parser.add_argument("--rho", type=float, default=DEFAULT_RHO)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=None)
    parser.add_argument("--shard-id-env", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    if args.n_samples < 2 or args.top_k < 2 or args.num_shards < 1:
        parser.error("n_samples and top_k must be >=2; num_shards must be >=1")
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
