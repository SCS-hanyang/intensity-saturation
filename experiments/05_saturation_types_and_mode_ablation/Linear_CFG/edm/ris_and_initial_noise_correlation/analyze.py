#!/usr/bin/env python3
"""Pair initial-noise projections with RIS measurements in conditional EDM samples.

The script reads class statistics and raw ``w=1`` samples from
``/path/to/outputs/Covariance_ImageNetGenerated``.  Each sample is paired with the
standard-normal latent reproduced from its recorded seed.  Outputs stay below the
selected results directory.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze.py').parent
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"

IMAGE_SHAPE = (3, 64, 64)
DIMENSION = math.prod(IMAGE_SHAPE)
N_PIXELS = IMAGE_SHAPE[1] * IMAGE_SHAPE[2]
PRIMARY_ALPHA = 0.95
PRIMARY_TAU = 0.20
TOP_RANKS = (1, 2, 3, 4, 5)
LOWER_RANKS = (21, 22, 23, 24, 25)
RANDOM_DIRECTIONS = 5
WEIGHT_DIR = "w1"


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(jsonable(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def torch_load(path: Path, *, mmap: bool = False) -> Any:
    kwargs: dict[str, Any] = {"map_location": "cpu", "weights_only": False}
    if mmap:
        kwargs["mmap"] = True
    try:
        return torch.load(path, **kwargs)
    except TypeError:
        kwargs.pop("mmap", None)
        return torch.load(path, **kwargs)


def parse_float_list(text: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    if len(values) == 0:
        raise argparse.ArgumentTypeError("expected one or more comma-separated values")
    return values


def parse_rank_list(text: str) -> tuple[int, ...]:
    values = tuple(sorted({int(item.strip()) for item in text.split(",") if item.strip()}))
    if len(values) == 0 or min(values) < 1:
        raise argparse.ArgumentTypeError("ranks must be positive integers")
    return values


def class_paths(data_root: Path, class_idx: int) -> dict[str, Path]:
    class_dir = data_root / f"class_{class_idx}"
    sample_root = class_dir / "cfg_samples"
    weight_root = sample_root / "cfg" / WEIGHT_DIR
    return {
        "class_dir": class_dir,
        "mean": class_dir / "mean.pt",
        "covariance": class_dir / "covariance.pt",
        "config": sample_root / "config.json",
        "meta": weight_root / "meta.json",
        "final": weight_root / "final.npy",
    }


def discover_classes(data_root: Path) -> list[int]:
    found: list[int] = []
    for class_dir in sorted(data_root.glob("class_*")):
        if not class_dir.is_dir():
            continue
        suffix = class_dir.name.removeprefix("class_")
        if not suffix.isdigit():
            continue
        class_idx = int(suffix)
        paths = class_paths(data_root, class_idx)
        required = ("mean", "covariance", "config", "meta", "final")
        if all(paths[key].is_file() for key in required):
            found.append(class_idx)
    return sorted(found)


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(choice)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is unavailable")
    return device


def make_latents(seed_values: Sequence[int]) -> torch.Tensor:
    """Reproduce the float32 latent draw used by the original generator."""
    latents = torch.empty((len(seed_values), DIMENSION), dtype=torch.float32)
    for row, seed in enumerate(seed_values):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        latents[row] = torch.randn(IMAGE_SHAPE, generator=generator).reshape(-1)
    return latents


def load_mean(path: Path) -> np.ndarray:
    value = torch_load(path)
    if isinstance(value, dict):
        for key in ("mean", "mu", "mean_cond", "mean_good_cond"):
            if key in value:
                value = value[key]
                break
    mean = torch.as_tensor(value).reshape(-1).to(torch.float32)
    if mean.numel() != DIMENSION:
        raise ValueError(f"{path} contains {mean.numel()} values; expected {DIMENSION}")
    return mean.numpy()


def load_prefix_basis(
    covariance_path: Path,
    cache_path: Path | None,
    max_rank: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path) as cached:
            basis = cached["basis"].astype(np.float32, copy=False)
            eigenvalues = cached["eigenvalues"].astype(np.float64, copy=False)
            error = float(cached["orthogonality_error"])
        if basis.shape == (DIMENSION, max_rank) and eigenvalues.shape == (max_rank,):
            return basis, eigenvalues, error

    value = torch_load(covariance_path, mmap=True)
    if not isinstance(value, (tuple, list)) or len(value) < 2:
        raise TypeError(f"{covariance_path} must contain an SVD tuple")
    full_basis = value[0]
    spectrum = torch.as_tensor(value[1]).reshape(-1).to(torch.float64)
    if tuple(full_basis.shape) != (DIMENSION, DIMENSION):
        raise ValueError(f"unexpected basis shape {tuple(full_basis.shape)}")
    if spectrum.numel() != DIMENSION:
        raise ValueError(f"unexpected spectrum length {spectrum.numel()}")

    scale = max(float(spectrum.abs().max()), 1.0)
    order_violation = float((spectrum[1:] - spectrum[:-1]).max())
    if order_violation > 1e-9 * scale:
        indices = torch.argsort(spectrum, descending=True)[:max_rank]
    else:
        indices = torch.arange(max_rank)
    prefix = full_basis[:, indices].to(torch.float32).clone()
    eigenvalues = spectrum[indices].clone()
    gram = prefix.T.to(torch.float64) @ prefix.to(torch.float64)
    error = float((gram - torch.eye(max_rank, dtype=torch.float64)).abs().max())
    if error > 2e-2:
        raise ValueError(f"basis orthogonality error is {error:.3e}")

    basis_np = prefix.numpy()
    eigenvalues_np = eigenvalues.numpy()
    if cache_path is not None:
        atomic_savez(
            cache_path,
            basis=basis_np,
            eigenvalues=eigenvalues_np,
            orthogonality_error=np.asarray(error, dtype=np.float64),
        )
    del value, full_basis, spectrum, prefix, eigenvalues, gram
    gc.collect()
    return basis_np, eigenvalues_np, error


def make_random_basis(
    prefix_basis: np.ndarray,
    class_idx: int,
    n_directions: int,
) -> np.ndarray:
    """Create deterministic directions orthogonal to the covariance prefix."""
    generator = torch.Generator(device="cpu").manual_seed(10_000_019 + int(class_idx))
    prefix = torch.from_numpy(prefix_basis).to(torch.float32)
    random = torch.randn((DIMENSION, n_directions), generator=generator)
    random -= prefix @ (prefix.T @ random)
    random, _ = torch.linalg.qr(random, mode="reduced")
    gram = random.T.to(torch.float64) @ random.to(torch.float64)
    error = float((gram - torch.eye(n_directions, dtype=torch.float64)).abs().max())
    leakage = float((prefix.T @ random).abs().max())
    if error > 2e-4 or leakage > 2e-4:
        raise ValueError(
            f"random basis check failed: orthogonality={error:.3e}, leakage={leakage:.3e}"
        )
    return random.numpy()


def validate_metadata(
    class_idx: int,
    paths: Mapping[str, Path],
    max_samples: int,
) -> tuple[np.memmap, np.ndarray, float, dict[str, Any], dict[str, Any]]:
    config = load_json(paths["config"])
    meta = load_json(paths["meta"])
    if int(config.get("class_idx", -1)) != class_idx:
        raise ValueError(f"class mismatch in {paths['config']}")
    if int(meta.get("class_idx", -1)) != class_idx:
        raise ValueError(f"class mismatch in {paths['meta']}")
    if not math.isclose(float(meta.get("weight", math.nan)), 1.0):
        raise ValueError(f"{paths['meta']} does not describe w=1")

    array = np.load(paths["final"], mmap_mode="r")
    if array.ndim != 4 or tuple(array.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(f"unexpected sample shape {array.shape}")
    recorded_n = int(meta.get("n_samples", -1))
    if recorded_n != int(array.shape[0]):
        raise ValueError(f"sample count mismatch in {paths['meta']}")

    seeds = config.get("seeds", {})
    seed_start = int(seeds.get("start", config.get("seed_offset", 0)))
    seed_count = int(seeds.get("n", config.get("n_samples", array.shape[0])))
    if seed_count != int(array.shape[0]):
        raise ValueError(f"seed count mismatch in {paths['config']}")
    n_samples = min(int(max_samples), int(array.shape[0]))
    seed_values = np.arange(seed_start, seed_start + n_samples, dtype=np.int64)
    sigma_t = float(config.get("sigma_max", 80.0))
    return array, seed_values, sigma_t, config, meta


def ris_counts(
    images: torch.Tensor,
    alphas: Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return absolute, same-sign, black, and white RIS pixel counts."""
    absolute_rows: list[torch.Tensor] = []
    same_rows: list[torch.Tensor] = []
    black_rows: list[torch.Tensor] = []
    white_rows: list[torch.Tensor] = []
    channel_min = images.amin(dim=1)
    channel_max = images.amax(dim=1)
    for alpha in alphas:
        absolute = (images.abs() > float(alpha)).all(dim=1)
        white = channel_min > float(alpha)
        black = channel_max < -float(alpha)
        same = white | black
        absolute_rows.append(absolute.sum(dim=(-2, -1)))
        same_rows.append(same.sum(dim=(-2, -1)))
        black_rows.append(black.sum(dim=(-2, -1)))
        white_rows.append(white.sum(dim=(-2, -1)))
    return tuple(
        torch.stack(rows, dim=0).to(torch.int32)
        for rows in (absolute_rows, same_rows, black_rows, white_rows)
    )


def distribution_moments(values: np.ndarray) -> dict[str, list[float]]:
    values64 = values.astype(np.float64)
    mean = values64.mean(axis=0)
    centered = values64 - mean
    std = np.sqrt(np.mean(centered**2, axis=0))
    safe = np.where(std > 0, std, np.nan)
    skewness = np.mean((centered / safe) ** 3, axis=0)
    excess_kurtosis = np.mean((centered / safe) ** 4, axis=0) - 3.0
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "skewness": skewness.tolist(),
        "excess_kurtosis": excess_kurtosis.tolist(),
    }


def analyze_class(
    class_idx: int,
    args: argparse.Namespace,
    device: torch.device,
    latent_cache: dict[tuple[int, int, int], torch.Tensor],
) -> dict[str, Any]:
    paths = class_paths(args.data_root, class_idx)
    final, seed_values, sigma_t, config, meta = validate_metadata(
        class_idx, paths, args.max_samples
    )
    n_samples = int(seed_values.size)
    max_rank = max(max(args.top_ranks), max(args.lower_ranks))
    cache_path = args.results_root / "cache" / f"class_{class_idx:03d}_top{max_rank}.npz"
    prefix, eigenvalues, ortho_error = load_prefix_basis(
        paths["covariance"], cache_path, max_rank
    )

    top_indices = np.asarray(args.top_ranks, dtype=np.int64) - 1
    lower_indices = np.asarray(args.lower_ranks, dtype=np.int64) - 1
    top_basis_np = np.ascontiguousarray(prefix[:, top_indices])
    lower_basis_np = np.ascontiguousarray(prefix[:, lower_indices])
    random_basis_np = make_random_basis(prefix, class_idx, args.random_directions)

    latent_key = (int(seed_values[0]), int(seed_values[-1]), n_samples)
    if latent_key not in latent_cache:
        print(
            f"[latents] reproducing seeds {latent_key[0]} through {latent_key[1]}",
            flush=True,
        )
        latent_cache[latent_key] = make_latents(seed_values.tolist()).to(device)
    latents = latent_cache[latent_key]
    top_basis = torch.from_numpy(top_basis_np).to(device)
    lower_basis = torch.from_numpy(lower_basis_np).to(device)
    random_basis = torch.from_numpy(random_basis_np).to(device)
    z_top = (latents @ top_basis).to(torch.float32).cpu().numpy()
    z_lower = (latents @ lower_basis).to(torch.float32).cpu().numpy()
    z_random = (latents @ random_basis).to(torch.float32).cpu().numpy()

    mean_np = load_mean(paths["mean"])
    mean = torch.from_numpy(mean_np).to(device)
    mu_projection = (mean @ top_basis).to(torch.float64).cpu().numpy()
    lambda_top = eigenvalues[top_indices]
    gain_ode = np.sqrt(lambda_top / (lambda_top + sigma_t**2))
    linear_coeff_pred = gain_ode * (sigma_t * z_top.astype(np.float64) - mu_projection)

    n_alpha = len(args.alphas)
    shape = (n_alpha, n_samples)
    absolute_count = np.empty(shape, dtype=np.uint16)
    same_sign_count = np.empty(shape, dtype=np.uint16)
    black_count = np.empty(shape, dtype=np.uint16)
    white_count = np.empty(shape, dtype=np.uint16)

    for start in range(0, n_samples, args.batch_size):
        stop = min(start + args.batch_size, n_samples)
        block_np = np.asarray(final[start:stop], dtype=np.float32)
        block = torch.from_numpy(block_np).to(device)
        if not torch.isfinite(block).all():
            raise ValueError(f"non-finite image values in rows [{start}, {stop})")
        counts = ris_counts(block, args.alphas)
        for destination, source in zip(
            (absolute_count, same_sign_count, black_count, white_count), counts, strict=True
        ):
            destination[:, start:stop] = source.cpu().numpy().astype(np.uint16, copy=False)
        del block

    primary_alpha_index = int(
        np.argmin(np.abs(np.asarray(args.alphas, dtype=np.float64) - PRIMARY_ALPHA))
    )
    if not math.isclose(args.alphas[primary_alpha_index], PRIMARY_ALPHA, abs_tol=1e-12):
        raise ValueError(f"alphas must include the primary value {PRIMARY_ALPHA}")
    primary_coverage = absolute_count[primary_alpha_index].astype(np.float64) / N_PIXELS

    raw_path = args.results_root / "raw" / f"class_{class_idx:03d}.npz"
    atomic_savez(
        raw_path,
        class_idx=np.asarray(class_idx, dtype=np.int32),
        seed_values=seed_values.astype(np.int64),
        sigma_t=np.asarray(sigma_t, dtype=np.float64),
        top_ranks=np.asarray(args.top_ranks, dtype=np.int16),
        lower_ranks=np.asarray(args.lower_ranks, dtype=np.int16),
        alphas=np.asarray(args.alphas, dtype=np.float64),
        z_top=z_top.astype(np.float32),
        z_lower=z_lower.astype(np.float32),
        z_random=z_random.astype(np.float32),
        raw_projection_top=(sigma_t * z_top).astype(np.float32),
        linear_coeff_pred_top=linear_coeff_pred.astype(np.float32),
        lambda_top=lambda_top.astype(np.float64),
        mu_projection_top=mu_projection.astype(np.float64),
        gain_ode_top=gain_ode.astype(np.float64),
        absolute_count=absolute_count,
        same_sign_count=same_sign_count,
        black_count=black_count,
        white_count=white_count,
    )

    summary: dict[str, Any] = {
        "class_idx": class_idx,
        "n_samples": n_samples,
        "seed_start": int(seed_values[0]),
        "seed_end": int(seed_values[-1]),
        "sigma_t": sigma_t,
        "top_ranks": args.top_ranks,
        "lower_ranks": args.lower_ranks,
        "random_directions": args.random_directions,
        "alphas": args.alphas,
        "primary_alpha": PRIMARY_ALPHA,
        "primary_tau": PRIMARY_TAU,
        "basis_orthogonality_error": ortho_error,
        "z_top_moments": distribution_moments(z_top),
        "z_lower_moments": distribution_moments(z_lower),
        "z_random_moments": distribution_moments(z_random),
        "mean_absolute_coverage": float(primary_coverage.mean()),
        "severe_event_rate": float(np.mean(primary_coverage >= PRIMARY_TAU)),
        "source_final": paths["final"],
        "source_config": paths["config"],
        "source_meta": paths["meta"],
        "config": config,
        "meta": meta,
        "raw_output": raw_path,
    }
    summary_path = args.results_root / "summaries" / f"class_{class_idx:03d}.json"
    atomic_json(summary_path, summary)
    del top_basis, lower_basis, random_basis, mean
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def build_inventory(data_root: Path, classes: Iterable[int]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for class_idx in classes:
        paths = class_paths(data_root, class_idx)
        rows.append(
            {
                "class_idx": class_idx,
                "mean": paths["mean"],
                "covariance": paths["covariance"],
                "config": paths["config"],
                "meta": paths["meta"],
                "final": paths["final"],
            }
        )
    return {"data_root": data_root, "n_classes": len(rows), "classes": rows}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--classes", type=int, nargs="+", default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--top-ranks", type=parse_rank_list, default=TOP_RANKS)
    parser.add_argument("--lower-ranks", type=parse_rank_list, default=LOWER_RANKS)
    parser.add_argument("--random-directions", type=int, default=RANDOM_DIRECTIONS)
    parser.add_argument("--alphas", type=parse_float_list, default=(0.90, 0.95, 0.975))
    parser.add_argument("--max-samples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.results_root = args.results_root.resolve()
    args.results_root.mkdir(parents=True, exist_ok=True)
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("shard-id must satisfy 0 <= shard-id < num-shards")
    if args.random_directions < 1:
        raise ValueError("random-directions must be positive")

    all_classes = args.classes if args.classes is not None else discover_classes(args.data_root)
    all_classes = sorted({int(value) for value in all_classes})
    atomic_json(
        args.results_root / "manifests" / "inventory.json",
        build_inventory(args.data_root, all_classes),
    )
    classes = all_classes[args.shard_id :: args.num_shards]
    device = resolve_device(args.device)
    print(
        f"[setup] device={device} shard={args.shard_id}/{args.num_shards} "
        f"classes={classes} results={args.results_root}",
        flush=True,
    )

    latent_cache: dict[tuple[int, int, int], torch.Tensor] = {}
    for class_idx in classes:
        summary_path = args.results_root / "summaries" / f"class_{class_idx:03d}.json"
        raw_path = args.results_root / "raw" / f"class_{class_idx:03d}.npz"
        if summary_path.is_file() and raw_path.is_file() and not args.overwrite:
            print(f"[class {class_idx}] complete, skipping", flush=True)
            continue
        started = time.time()
        summary = analyze_class(class_idx, args, device, latent_cache)
        print(
            f"[class {class_idx}] n={summary['n_samples']} "
            f"coverage={summary['mean_absolute_coverage']:.6f} "
            f"severe={summary['severe_event_rate']:.6f} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
