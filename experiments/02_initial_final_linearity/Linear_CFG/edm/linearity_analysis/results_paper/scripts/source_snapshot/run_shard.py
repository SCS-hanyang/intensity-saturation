#!/usr/bin/env python3
"""Generate real EDM trajectories and analyze one class shard."""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/run_shard.py').parent
EDM_ROOT = SCRIPT_DIR.parent
if str(EDM_ROOT) not in sys.path:
    sys.path.insert(0, str(EDM_ROOT))

from common import (  # noqa: E402
    DEFAULT_NUM_STEPS,
    DEFAULT_RHO,
    DEFAULT_SIGMA_MAX,
    DEFAULT_SIGMA_MIN,
    IMAGE_SHAPE,
    analyze_projected_trajectory,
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


DEFAULT_STATS_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_MODEL_PATH = EDM_ROOT / "pretrained" / "edm-imagenet-64x64-cond-adm.pkl"
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"


def load_model(path: Path, device: torch.device) -> torch.nn.Module:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if isinstance(payload, dict):
        for key in ("ema", "net", "model"):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise KeyError(f"{path} contains no recognized network key")
    return payload.to(device).eval().requires_grad_(False)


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
        "experiment": "top_eigenmode_stepwise_gaussian_linearity",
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
        "dynamic_mean_primary": "all-seed sample mean at each model-call state distribution",
        "dynamic_mean_sensitivity": "leave-one-out sample mean",
        "save_final_images": bool(args.save_final_images),
    }


def class_paths(results_root: Path, class_idx: int) -> Dict[str, Path]:
    tag = f"class_{class_idx:03d}"
    return {
        "shared": results_root / "_shared" / "per_class" / tag,
        "fixed": results_root / "gaussian_denoiser" / "per_class" / tag,
        "dynamic": results_root / "dynamic_gaussian_denoiser" / "per_class" / tag,
    }


def completed(paths: Dict[str, Path], expected_hash: str) -> bool:
    for key in ("shared", "fixed", "dynamic"):
        marker = paths[key] / "complete.json"
        if not marker.is_file():
            return False
        with marker.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("config_hash") != expected_hash:
            return False
    return True


@torch.no_grad()
def generate_class_trajectory(
    net: torch.nn.Module,
    class_idx: int,
    seeds: np.ndarray,
    sigmas: np.ndarray,
    u_top_np: np.ndarray,
    mu_np: np.ndarray,
    batch_size: int,
    device: torch.device,
    save_final_images: bool,
) -> Dict[str, np.ndarray]:
    n_samples = int(seeds.size)
    num_steps = int(sigmas.size - 1)
    top_k = int(u_top_np.shape[1])
    state = np.empty((n_samples, num_steps + 1, top_k), dtype=np.float32)
    model_d = np.empty((n_samples, num_steps, top_k), dtype=np.float32)
    euler = np.empty((n_samples, num_steps - 1, top_k), dtype=np.float32)
    model_d2 = np.empty((n_samples, num_steps - 1, top_k), dtype=np.float32)
    final_images = (
        np.empty((n_samples, *IMAGE_SHAPE), dtype=np.float16) if save_final_images else None
    )

    u_top = torch.from_numpy(u_top_np).to(device=device, dtype=torch.float64)
    mu = torch.from_numpy(mu_np).to(device=device, dtype=torch.float64)
    label_dim = int(getattr(net, "label_dim", 0))
    if label_dim and not (0 <= class_idx < label_dim):
        raise ValueError(f"class {class_idx} is outside model label_dim={label_dim}")

    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)
        batch_seeds = seeds[start:stop]
        latents = make_latents(batch_seeds).to(device=device, dtype=torch.float64)
        x = latents * float(sigmas[0])
        if label_dim:
            labels = torch.zeros((stop - start, label_dim), device=device, dtype=torch.float32)
            labels[:, class_idx] = 1.0
        else:
            labels = None

        state[start:stop, 0, :] = project_centered(x, mu, u_top).cpu().numpy().astype(np.float32)
        for step in range(num_steps):
            sigma_cur = float(sigmas[step])
            sigma_next = float(sigmas[step + 1])
            delta = sigma_next - sigma_cur
            sigma_tensor = torch.as_tensor(sigma_cur, device=device, dtype=torch.float64)
            denoised = net(x.to(torch.float32), sigma_tensor, labels).to(torch.float64)
            model_d[start:stop, step, :] = (
                project_centered(denoised, mu, u_top).cpu().numpy().astype(np.float32)
            )
            drift = (x - denoised) / sigma_cur
            proposal = x + delta * drift
            if step < num_steps - 1:
                euler[start:stop, step, :] = (
                    project_centered(proposal, mu, u_top).cpu().numpy().astype(np.float32)
                )
                sigma_next_tensor = torch.as_tensor(sigma_next, device=device, dtype=torch.float64)
                denoised_next = net(
                    proposal.to(torch.float32), sigma_next_tensor, labels
                ).to(torch.float64)
                model_d2[start:stop, step, :] = (
                    project_centered(denoised_next, mu, u_top).cpu().numpy().astype(np.float32)
                )
                drift_next = (proposal - denoised_next) / sigma_next
                x_next = x + 0.5 * delta * (drift + drift_next)
            else:
                x_next = proposal
            state[start:stop, step + 1, :] = (
                project_centered(x_next, mu, u_top).cpu().numpy().astype(np.float32)
            )
            x = x_next

        if final_images is not None:
            final_images[start:stop] = x.cpu().numpy().astype(np.float16)
        print(
            f"    class={class_idx:03d} samples={stop:4d}/{n_samples} ",
            f"gpu={torch.cuda.current_device() if device.type == 'cuda' else 'cpu'}",
            flush=True,
        )
        del latents, x, labels
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output = {
        "seed": seeds.astype(np.int64),
        "sigma": sigmas.astype(np.float64),
        "state_coeff": state,
        "model_denoised_coeff": model_d,
        "euler_state_coeff": euler,
        "model_corrector_denoised_coeff": model_d2,
    }
    if final_images is not None:
        output["final_images"] = final_images
    return output


def save_class_results(
    paths: Dict[str, Path],
    config: Dict[str, Any],
    config_sha: str,
    class_idx: int,
    basis_info: Dict[str, float],
    u_top: np.ndarray,
    eigenvalues: np.ndarray,
    mu: np.ndarray,
    raw: Dict[str, np.ndarray],
) -> None:
    shared = paths["shared"]
    fixed = paths["fixed"]
    dynamic = paths["dynamic"]
    shared.mkdir(parents=True, exist_ok=True)
    fixed.mkdir(parents=True, exist_ok=True)
    dynamic.mkdir(parents=True, exist_ok=True)

    final_images = raw.pop("final_images", None)
    save_npz(shared / "trajectory_coefficients.npz", **raw)
    if final_images is not None:
        np.save(shared / "final.npy", final_images, allow_pickle=False)
    save_npz(
        shared / "basis.npz",
        u_top=u_top.astype(np.float32),
        eigenvalues=eigenvalues.astype(np.float64),
        mean=mu.astype(np.float32),
        mean_projection=(mu.astype(np.float64) @ u_top.astype(np.float64)),
    )

    fixed_metrics, dynamic_metrics, fixed_raw, dynamic_raw = analyze_projected_trajectory(
        raw["state_coeff"],
        raw["model_denoised_coeff"],
        raw["euler_state_coeff"],
        raw["model_corrector_denoised_coeff"],
        raw["sigma"],
        eigenvalues,
    )
    save_npz(fixed / "coefficients.npz", **fixed_raw)
    save_npz(fixed / "metrics.npz", **fixed_metrics)
    save_npz(dynamic / "coefficients.npz", **dynamic_raw)
    save_npz(dynamic / "metrics.npz", **dynamic_metrics)

    common_meta = {
        "class_idx": int(class_idx),
        "config": config,
        "config_hash": config_sha,
        "basis": basis_info,
        "lambda_top1": float(eigenvalues[0]),
        "lambda_topk": float(eigenvalues[-1]),
        "n_samples": int(raw["state_coeff"].shape[0]),
        "top_k": int(raw["state_coeff"].shape[-1]),
    }
    save_json(shared / "metadata.json", {**common_meta, "role": "shared actual-model cache"})
    save_json(fixed / "metadata.json", {**common_meta, "variant": "fixed Gaussian denoiser"})
    save_json(
        dynamic / "metadata.json",
        {
            **common_meta,
            "variant": "dynamic Gaussian denoiser",
            "primary_mean": "all 1024 seeds",
            "sensitivity_mean": "leave one out",
        },
    )
    marker = {"class_idx": int(class_idx), "config_hash": config_sha, "complete": True}
    save_json(shared / "complete.json", marker)
    save_json(fixed / "complete.json", marker)
    save_json(dynamic / "complete.json", marker)


def load_shared_raw(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path / "trajectory_coefficients.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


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
    args.results_root.mkdir(parents=True, exist_ok=True)
    config_path = args.results_root / "experiment_config.json"
    if config_path.is_file() and not args.overwrite:
        with config_path.open("r", encoding="utf-8") as handle:
            existing_config = json.load(handle)
        existing_hash = existing_config.get("config_hash")
        if existing_hash and existing_hash != config_sha:
            raise RuntimeError(
                f"{config_path} belongs to config {existing_hash[:12]}; "
                "select a new results root or pass --overwrite"
            )
    save_json(config_path, {**config, "config_hash": config_sha})
    sigmas = build_sigma_schedule(
        args.num_steps, args.sigma_min, args.sigma_max, args.rho
    )
    seeds = np.arange(args.seed_start, args.seed_start + args.n_samples, dtype=np.int64)
    print(
        f"[shard {shard_id}/{args.num_shards}] classes={shard_classes} ",
        f"samples={args.n_samples} config={config_sha[:12]}",
        flush=True,
    )

    device = torch.device(args.device)
    net = None
    if not args.analysis_only:
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable")
            torch.cuda.set_device(device)
        net = load_model(args.model_path, device)

    for position, class_idx in enumerate(shard_classes, start=1):
        started = time.time()
        paths = class_paths(args.results_root, class_idx)
        if not args.overwrite:
            for result_role in ("shared", "fixed", "dynamic"):
                marker_path = paths[result_role] / "complete.json"
                if marker_path.is_file():
                    with marker_path.open("r", encoding="utf-8") as handle:
                        marker_data = json.load(handle)
                    marker_hash = marker_data.get("config_hash")
                    if marker_hash and marker_hash != config_sha:
                        raise RuntimeError(
                            f"{marker_path} belongs to config {marker_hash[:12]}; "
                            "select a new results root or pass --overwrite"
                        )
        if completed(paths, config_sha) and not args.overwrite:
            print(f"[skip] class={class_idx:03d} already complete", flush=True)
            continue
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
        if args.analysis_only:
            metadata_path = paths["shared"] / "metadata.json"
            if not metadata_path.is_file():
                raise FileNotFoundError(f"analysis-only needs {metadata_path}")
            with metadata_path.open("r", encoding="utf-8") as handle:
                shared_metadata = json.load(handle)
            if shared_metadata.get("config_hash") != config_sha:
                raise RuntimeError(f"analysis-only config mismatch for class {class_idx}")
            raw = load_shared_raw(paths["shared"])
        else:
            assert net is not None
            raw = generate_class_trajectory(
                net,
                class_idx,
                seeds,
                sigmas,
                u_top,
                mu,
                args.batch_size,
                device,
                args.save_final_images,
            )
        save_class_results(
            paths,
            config,
            config_sha,
            class_idx,
            basis_info,
            u_top,
            eigenvalues,
            mu,
            raw,
        )
        print(
            f"[done] class={class_idx:03d} elapsed={time.time() - started:.1f}s",
            flush=True,
        )
        del raw, u_top, eigenvalues, mu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--stats-root", type=Path, default=DEFAULT_STATS_ROOT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--classes", nargs="*", default=None, help="class IDs or inclusive ranges")
    parser.add_argument("--n-samples", type=int, default=1024)
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--sigma-min", type=float, default=DEFAULT_SIGMA_MIN)
    parser.add_argument("--sigma-max", type=float, default=DEFAULT_SIGMA_MAX)
    parser.add_argument("--rho", type=float, default=DEFAULT_RHO)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=None)
    parser.add_argument("--shard-id-env", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--save-final-images",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    if args.n_samples < 2:
        parser.error("--n-samples must be at least 2")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.num_shards < 1:
        parser.error("--num-shards must be positive")
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
