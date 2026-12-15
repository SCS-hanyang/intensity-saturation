#!/usr/bin/env python3
"""Generate conditional EDM images after centered top-eigenmode ablations."""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


IMAGE_SHAPE = (3, 64, 64)
DIMENSION = int(np.prod(IMAGE_SHAPE))
RANKS = (1, 2, 3, 4, 5)
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_EDM_ROOT = Path("/path/to/workspace/Linear_CFG/edm")
DEFAULT_COND_PKL = DEFAULT_EDM_ROOT / "pretrained/edm-imagenet-64x64-cond-adm.pkl"
DEFAULT_BASIS_CACHE = (
    DEFAULT_EDM_ROOT / "ris_and_initial_noise_correlation/results/cache"
)
DEFAULT_OUTPUT_SUBDIR = "centered_eigenmode_ablation/w1"


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def discover_classes(data_root: Path, basis_cache: Path) -> list[int]:
    classes: list[int] = []
    for class_dir in data_root.glob("class_*"):
        try:
            class_idx = int(class_dir.name.removeprefix("class_"))
        except ValueError:
            continue
        required = (
            class_dir / "mean.pt",
            class_dir / "cfg_samples/config.json",
            class_dir / "cfg_samples/cfg/w1/final.npy",
            basis_cache / f"class_{class_idx:03d}_top25.npz",
        )
        if all(path.is_file() for path in required):
            classes.append(class_idx)
    return sorted(classes)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def load_mean(path: Path) -> np.ndarray:
    value = torch_load(path)
    if isinstance(value, dict):
        for key in ("mean", "mu", "mean_cond", "mean_good_cond"):
            if key in value:
                value = value[key]
                break
    mean = torch.as_tensor(value).reshape(-1).to(torch.float64)
    if mean.numel() != DIMENSION:
        raise ValueError(f"{path} has {mean.numel()} elements; expected {DIMENSION}")
    return mean.numpy()


def load_top5_basis(path: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    with np.load(path) as cached:
        basis = np.asarray(cached["basis"][:, :5], dtype=np.float64)
        eigenvalues = np.asarray(cached["eigenvalues"][:5], dtype=np.float64)
    if basis.shape != (DIMENSION, 5):
        raise ValueError(f"{path} has basis shape {basis.shape}")
    source_gram = basis.T @ basis
    source_error = float(np.max(np.abs(source_gram - np.eye(5))))
    norms = np.linalg.norm(basis, axis=0)
    if np.any(norms <= 0.0):
        raise ValueError(f"{path} contains a zero-length basis vector")
    basis = basis / norms
    normalized_error = float(np.max(np.abs(basis.T @ basis - np.eye(5))))
    if normalized_error > 1e-4:
        raise ValueError(
            f"{path} normalized orthogonality error is {normalized_error:.3e}"
        )
    return basis, eigenvalues, source_error, normalized_error


def make_latents(seeds: Sequence[int], device: torch.device) -> torch.Tensor:
    """Reproduce the float32 CPU draws used for the recorded w1 samples."""
    values = torch.empty((len(seeds), *IMAGE_SHAPE), dtype=torch.float32)
    for row, seed in enumerate(seeds):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        values[row] = torch.randn(IMAGE_SHAPE, generator=generator)
    return values.to(device=device, dtype=torch.float64)


def sigma_schedule(
    *,
    num_steps: int,
    sigma_min: float,
    sigma_max: float,
    rho: float,
    round_sigma,
    device: torch.device,
) -> torch.Tensor:
    indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    sigmas = (
        sigma_max ** (1.0 / rho)
        + indices / (num_steps - 1)
        * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
    ) ** rho
    sigmas = round_sigma(sigmas)
    return torch.cat([sigmas, torch.zeros_like(sigmas[:1])])


def load_model(path: Path, edm_root: Path, device: torch.device):
    if str(edm_root) not in sys.path:
        sys.path.insert(0, str(edm_root))
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if isinstance(payload, dict):
        for key in ("ema", "net", "model"):
            if key in payload:
                network = payload[key]
                break
        else:
            raise KeyError(f"model object is missing from {path}; keys={list(payload)}")
    else:
        network = payload
    network = network.to(device).eval().requires_grad_(False)
    if int(network.img_channels) != IMAGE_SHAPE[0]:
        raise ValueError(f"model img_channels={network.img_channels}")
    if int(network.img_resolution) != IMAGE_SHAPE[1]:
        raise ValueError(f"model img_resolution={network.img_resolution}")
    return network


def centered_ablation_states(
    initial_state: torch.Tensor,
    mean: torch.Tensor,
    basis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return five states with one centered covariance coordinate fixed to zero."""
    flat = initial_state.flatten(1)
    raw_projection = flat @ basis
    mean_projection = mean @ basis
    adjustment = (mean_projection.unsqueeze(0) - raw_projection).unsqueeze(-1)
    states = flat.unsqueeze(1) + adjustment * basis.T.unsqueeze(0)
    centered_projection = torch.einsum("brd,di->bri", states - mean, basis)
    selected_residual = torch.diagonal(centered_projection, dim1=1, dim2=2)
    return states.reshape(-1, *initial_state.shape[1:]), raw_projection, selected_residual


@torch.no_grad()
def conditional_heun(
    initial_state: torch.Tensor,
    network,
    labels: torch.Tensor,
    sigmas: torch.Tensor,
) -> torch.Tensor:
    x = initial_state
    final_step = len(sigmas) - 2
    for step in range(len(sigmas) - 1):
        sigma_cur = sigmas[step]
        sigma_next = sigmas[step + 1]
        delta = sigma_next - sigma_cur
        denoised = network(x.to(torch.float32), sigma_cur, labels).to(torch.float64)
        derivative = (x - denoised) / sigma_cur
        predicted = x + delta * derivative
        if step == final_step:
            x = predicted
            continue
        denoised_next = network(
            predicted.to(torch.float32), sigma_next, labels
        ).to(torch.float64)
        derivative_next = (predicted - denoised_next) / sigma_next
        x = x + delta * 0.5 * (derivative + derivative_next)
    return x


def class_labels(network, class_idx: int, batch: int, device: torch.device) -> torch.Tensor:
    label_dim = int(getattr(network, "label_dim", 0))
    if not 0 <= class_idx < label_dim:
        raise ValueError(f"class {class_idx} is outside label_dim={label_dim}")
    labels = torch.zeros((batch, label_dim), dtype=torch.float32, device=device)
    labels[:, class_idx] = 1.0
    return labels


def output_directory(output_root: Path, class_idx: int, output_subdir: str) -> Path:
    return output_root / f"class_{class_idx}" / output_subdir


def is_complete(root: Path, n_samples: int) -> bool:
    if not (root / "config.json").is_file():
        return False
    for rank in RANKS:
        final_path = root / f"u{rank}_removed/final.npy"
        meta_path = root / f"u{rank}_removed/meta.json"
        if not final_path.is_file() or not meta_path.is_file():
            return False
        array = np.load(final_path, mmap_mode="r")
        if array.shape != (n_samples, *IMAGE_SHAPE):
            return False
    return True


def prepare_outputs(
    root: Path,
    n_samples: int,
    store_dtype: np.dtype,
    overwrite: bool,
) -> tuple[dict[int, np.memmap], dict[int, Path]]:
    arrays: dict[int, np.memmap] = {}
    partial_paths: dict[int, Path] = {}
    for rank in RANKS:
        rank_dir = root / f"u{rank}_removed"
        rank_dir.mkdir(parents=True, exist_ok=True)
        final_path = rank_dir / "final.npy"
        partial_path = rank_dir / ".final.partial.npy"
        if final_path.exists() and not overwrite:
            raise FileExistsError(f"incomplete class output contains {final_path}")
        if partial_path.exists():
            partial_path.unlink()
        arrays[rank] = np.lib.format.open_memmap(
            partial_path,
            mode="w+",
            dtype=store_dtype,
            shape=(n_samples, *IMAGE_SHAPE),
        )
        partial_paths[rank] = partial_path
    return arrays, partial_paths


def verify_original_replay(
    *,
    count: int,
    seeds: np.ndarray,
    sigma_max: torch.Tensor,
    network,
    class_idx: int,
    sigmas: torch.Tensor,
    original_path: Path,
    device: torch.device,
) -> dict[str, float]:
    if count <= 0:
        return {}
    latents = make_latents(seeds[:count].tolist(), device)
    labels = class_labels(network, class_idx, count, device)
    replay = conditional_heun(latents * sigma_max, network, labels, sigmas)
    replay_np = replay.cpu().numpy().astype(np.float16)
    recorded = np.asarray(np.load(original_path, mmap_mode="r")[:count], dtype=np.float16)
    difference = replay_np.astype(np.float32) - recorded.astype(np.float32)
    absolute_difference = np.abs(difference)
    result = {
        "count": int(count),
        "max_abs_error": float(np.max(absolute_difference)),
        "mean_abs_error": float(np.mean(absolute_difference)),
        "p99_abs_error": float(np.percentile(absolute_difference, 99.0)),
        "p999_abs_error": float(np.percentile(absolute_difference, 99.9)),
        "exact_fraction": float(np.mean(replay_np == recorded)),
    }
    if result["max_abs_error"] > 0.1 or result["mean_abs_error"] > 5e-4:
        raise RuntimeError(f"original w1 replay check failed: {result}")
    return result


@torch.no_grad()
def run_class(args: argparse.Namespace, class_idx: int, network, device: torch.device) -> None:
    class_dir = args.data_root / f"class_{class_idx}"
    source_config = load_json(class_dir / "cfg_samples/config.json")
    source_n = int(source_config["n_samples"])
    n_samples = source_n if args.n_samples is None else min(args.n_samples, source_n)
    seed_start = int(source_config.get("seeds", {}).get("start", source_config.get("seed_offset", 0)))
    seeds = np.arange(seed_start, seed_start + n_samples, dtype=np.int64)
    root = output_directory(args.output_root, class_idx, args.output_subdir)
    if is_complete(root, n_samples) and not args.overwrite:
        print(f"[class {class_idx}] complete; skipping", flush=True)
        return

    (
        basis_np,
        eigenvalues,
        source_orthogonality_error,
        normalized_orthogonality_error,
    ) = load_top5_basis(
        args.basis_cache / f"class_{class_idx:03d}_top25.npz"
    )
    mean_np = load_mean(class_dir / "mean.pt")
    basis = torch.from_numpy(basis_np).to(device=device, dtype=torch.float64)
    mean = torch.from_numpy(mean_np).to(device=device, dtype=torch.float64)
    mean_projection = (mean @ basis).cpu().numpy()

    num_steps = int(source_config.get("num_steps", 32))
    sigma_min = float(source_config.get("sigma_min", 0.002))
    sigma_max = float(source_config.get("sigma_max", 80.0))
    rho = float(source_config.get("rho", 7.0))
    sigmas = sigma_schedule(
        num_steps=num_steps,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        rho=rho,
        round_sigma=network.round_sigma,
        device=device,
    )
    replay = verify_original_replay(
        count=min(args.verify_replay, n_samples),
        seeds=seeds,
        sigma_max=sigmas[0],
        network=network,
        class_idx=class_idx,
        sigmas=sigmas,
        original_path=class_dir / "cfg_samples/cfg/w1/final.npy",
        device=device,
    )

    arrays, partial_paths = prepare_outputs(
        root, n_samples, np.dtype(args.store_dtype), args.overwrite
    )
    max_projection_residual = 0.0
    started = time.time()
    for start in range(0, n_samples, args.batch_size):
        stop = min(start + args.batch_size, n_samples)
        batch_seeds = seeds[start:stop]
        latents = make_latents(batch_seeds.tolist(), device)
        initial_state = latents * sigmas[0]
        intervened, _, residual = centered_ablation_states(initial_state, mean, basis)
        max_projection_residual = max(
            max_projection_residual, float(residual.abs().max().item())
        )
        intervened = intervened.reshape(len(batch_seeds), len(RANKS), *IMAGE_SHAPE)
        labels = class_labels(network, class_idx, len(batch_seeds), device)
        for rank_index, rank in enumerate(RANKS):
            generated = conditional_heun(
                intervened[:, rank_index], network, labels, sigmas
            )
            arrays[rank][start:stop] = (
                generated.cpu().numpy().astype(args.store_dtype)
            )
        if start == 0 or stop == n_samples or stop % 1000 == 0:
            elapsed = time.time() - started
            print(
                f"[class {class_idx}] {stop}/{n_samples} samples; elapsed={elapsed:.1f}s",
                flush=True,
            )

    for array in arrays.values():
        array.flush()
    arrays.clear()
    gc.collect()
    common = {
        "schema_version": 1,
        "experiment": "centered_eigenmode_ablation",
        "class_idx": int(class_idx),
        "n_samples": int(n_samples),
        "seeds": {"start": int(seeds[0]), "end": int(seeds[-1])},
        "intervention": "x_T' = x_T - u_i * (u_i^T x_T - u_i^T mu_c)",
        "constraint": "u_i^T (x_T' - mu_c) = 0",
        "basis": "leading eigenvectors of the class covariance",
        "ranks": list(RANKS),
        "mean_projection": mean_projection.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "basis_cache_source_orthogonality_error": source_orthogonality_error,
        "basis_normalized_orthogonality_error": normalized_orthogonality_error,
        "maximum_selected_centered_projection_residual": max_projection_residual,
        "generation": {
            "mode": "conditional EDM, w1, no guidance",
            "sampler": "deterministic second-order Heun",
            "num_steps": num_steps,
            "sigma_min": sigma_min,
            "sigma_max": sigma_max,
            "rho": rho,
            "store_dtype": args.store_dtype,
            "batch_size_per_mode": args.batch_size,
        },
        "source": {
            "class_mean": str((class_dir / "mean.pt").resolve()),
            "basis_cache": str(
                (args.basis_cache / f"class_{class_idx:03d}_top25.npz").resolve()
            ),
            "original_w1": str(
                (class_dir / "cfg_samples/cfg/w1/final.npy").resolve()
            ),
            "conditional_model": str(args.cond_pkl.resolve()),
        },
        "original_replay_check": replay,
        "elapsed_seconds": time.time() - started,
    }
    for rank in RANKS:
        rank_dir = root / f"u{rank}_removed"
        os.replace(partial_paths[rank], rank_dir / "final.npy")
        atomic_json(
            rank_dir / "meta.json",
            {
                **common,
                "removed_rank": rank,
                "target_mean_projection": float(mean_projection[rank - 1]),
                "final_array": {
                    "path": str((rank_dir / "final.npy").resolve()),
                    "shape": [n_samples, *IMAGE_SHAPE],
                    "dtype": args.store_dtype,
                },
            },
        )
    atomic_json(root / "config.json", common)
    print(
        f"[class {class_idx}] complete; residual={max_projection_residual:.3e}; "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )


def self_test() -> None:
    generator = torch.Generator(device="cpu").manual_seed(20260904)
    batch, dimension, ranks = 7, 24, 5
    raw = torch.randn((dimension, ranks), generator=generator, dtype=torch.float64)
    basis, _ = torch.linalg.qr(raw, mode="reduced")
    mean = torch.randn(dimension, generator=generator, dtype=torch.float64)
    state = torch.randn((batch, dimension), generator=generator, dtype=torch.float64)
    output, original_projection, residual = centered_ablation_states(
        state.reshape(batch, 1, 4, 6), mean, basis
    )
    output = output.reshape(batch, ranks, dimension)
    assert output.shape == (batch, ranks, dimension)
    assert original_projection.shape == (batch, ranks)
    assert float(residual.abs().max()) < 2e-12
    for rank in range(ranks):
        changed = output[:, rank] - state
        orthogonal_part = changed - (changed @ basis[:, rank]).unsqueeze(1) * basis[:, rank]
        assert float(orthogonal_part.abs().max()) < 2e-12
    print("centered intervention self-test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--output-subdir", default=DEFAULT_OUTPUT_SUBDIR)
    parser.add_argument("--basis-cache", type=Path, default=DEFAULT_BASIS_CACHE)
    parser.add_argument("--edm-root", type=Path, default=DEFAULT_EDM_ROOT)
    parser.add_argument("--cond-pkl", type=Path, default=DEFAULT_COND_PKL)
    parser.add_argument("--classes", type=int, nargs="*")
    parser.add_argument("--class-position", type=int)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--store-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-replay", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list-classes", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.output_root = (
        args.data_root if args.output_root is None else args.output_root.resolve()
    )
    args.basis_cache = args.basis_cache.resolve()
    args.edm_root = args.edm_root.resolve()
    args.cond_pkl = args.cond_pkl.resolve()
    if args.batch_size <= 0:
        parser.error("batch-size must be positive")
    if args.n_samples is not None and args.n_samples <= 0:
        parser.error("n-samples must be positive")
    if args.verify_replay < 0:
        parser.error("verify-replay must be nonnegative")
    return args


def main() -> int:
    args = parse_args()
    if args.self_test:
        self_test()
        return 0
    available = discover_classes(args.data_root, args.basis_cache)
    if args.list_classes:
        print("\n".join(str(value) for value in available))
        return 0
    if len(available) != 57:
        raise RuntimeError(f"expected 57 complete w1 classes; discovered {len(available)}")
    if args.class_position is not None:
        if not 0 <= args.class_position < len(available):
            raise ValueError(f"class-position={args.class_position} is outside the panel")
        selected = [available[args.class_position]]
    elif args.classes:
        selected = args.classes
        missing = sorted(set(selected) - set(available))
        if missing:
            raise ValueError(f"requested classes are unavailable: {missing}")
    else:
        selected = available
    device = torch.device(args.device)
    network = load_model(args.cond_pkl, args.edm_root, device)
    print(
        f"loaded conditional model on {device}; classes={selected}; "
        f"output_root={args.output_root}",
        flush=True,
    )
    for class_idx in selected:
        run_class(args, class_idx, network, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
