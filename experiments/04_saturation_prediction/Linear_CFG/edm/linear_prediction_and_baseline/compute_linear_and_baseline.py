#!/usr/bin/env python3
"""Per-class RIS-mask overlap counts: full analytic ODE vs. Gaussian baseline.

For each of the 50 classes with every CFG weight {1,2,2.5,3,3.5} and each of the
10,000 w=1 samples this stores, at alpha=0.95:

* actual RIS count       |R|,|G|,|B| > alpha on the trained-model sample
* predicted / intersection / union counts for
  - full_probability_ode : linear analytic prediction from the paired initial noise
  - baseline_gaussian_abs: one independent N(mean, cov) draw, |RGB| >= alpha
  - baseline_gaussian_white: same draw, RGB >= alpha
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common import (
    ALPHA,
    BASELINE_SEED_BASE,
    COHORT_SPECS,
    DEFAULT_DATA_ROOT,
    DEFAULT_RESULTS_ROOT,
    DIMENSION,
    IMAGE_SHAPE,
    METHOD_IDS,
    METHOD_SPECS,
    N_PIXELS,
    REQUIRED_WEIGHTS,
    abs_mask_inclusive,
    atomic_json,
    atomic_savez,
    class_paths,
    discover_full_weight_classes,
    load_json,
    make_initial_noise,
    probability_ode_gain,
    resolve_device,
    ris_mask,
    torch_load,
    white_mask,
)


DEFAULT_SIGMA_MAX = 80.0


def validate_inputs(data_root: Path, class_idx: int, max_samples: int | None):
    paths = class_paths(data_root, class_idx)
    final = np.load(paths["final"], mmap_mode="r")
    if final.ndim != 4 or tuple(final.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(f"unexpected image array shape {final.shape}")
    if paths["config"].is_file() and paths["meta"].is_file():
        config = load_json(paths["config"])
        meta = load_json(paths["meta"])
        if int(config.get("class_idx", -1)) != class_idx or int(meta.get("class_idx", -1)) != class_idx:
            raise ValueError(f"class mismatch for class {class_idx}")
        if not math.isclose(float(meta.get("weight", math.nan)), 1.0):
            raise ValueError(f"{paths['meta']} is not w=1")
        if int(meta.get("n_samples", -1)) != len(final):
            raise ValueError(f"sample count mismatch in {paths['meta']}")
        seed_meta = config.get("seeds", {})
        seed_start = int(seed_meta.get("start", config.get("seed_offset", 0)))
        if int(seed_meta.get("n", config.get("n_samples", len(final)))) != len(final):
            raise ValueError(f"seed count mismatch in {paths['config']}")
        if not math.isclose(float(config.get("sigma_max", DEFAULT_SIGMA_MAX)), DEFAULT_SIGMA_MAX):
            raise ValueError(f"unexpected sigma_max in {paths['config']}")
        config_missing = False
    else:
        # Classes 534/535/555 were generated with the same pipeline (seed n -> row n,
        # sigma_max=80) but their config/meta files were not stored.  The pairing is
        # verified downstream: the linear predictor must beat the unpaired baseline.
        config = {"sigma_max": DEFAULT_SIGMA_MAX, "seeds": {"start": 0, "n": len(final)}}
        meta = {"weight": 1.0, "n_samples": len(final)}
        seed_start = 0
        config_missing = True
    n_samples = len(final) if max_samples is None else min(len(final), max_samples)
    seeds = np.arange(seed_start, seed_start + n_samples, dtype=np.int64)
    return final, seeds, config, meta, paths, config_missing


def load_statistics(data_root: Path, class_idx: int, device: torch.device):
    paths = class_paths(data_root, class_idx)
    mean = torch.as_tensor(torch_load(paths["mean"])).reshape(-1).to(torch.float32)
    if mean.numel() != DIMENSION:
        raise ValueError(f"unexpected mean shape for class {class_idx}: {mean.shape}")
    covariance = torch_load(paths["covariance"], mmap=True)
    if not isinstance(covariance, (tuple, list)) or len(covariance) < 2:
        raise TypeError(f"unexpected covariance payload for class {class_idx}")
    basis = torch.as_tensor(covariance[0])
    eigenvalues = torch.as_tensor(covariance[1]).reshape(-1)
    if tuple(basis.shape) != (DIMENSION, DIMENSION) or eigenvalues.numel() != DIMENSION:
        raise ValueError(f"unexpected covariance shapes for class {class_idx}")
    if bool(torch.any(eigenvalues < -1e-7)):
        raise ValueError(f"negative covariance eigenvalue for class {class_idx}")
    return (
        mean.to(device),
        basis.to(device=device, dtype=torch.float32),
        eigenvalues.to(device=device, dtype=torch.float32),
    )


def record(mask_pred, mask_actual, method_index, start, stop, predicted, intersection, union):
    predicted[method_index, start:stop] = mask_pred.sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
    intersection[method_index, start:stop] = (
        (mask_actual & mask_pred).sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
    )
    union[method_index, start:stop] = (
        (mask_actual | mask_pred).sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()
    )


@torch.inference_mode()
def analyze_class(class_idx: int, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    started = time.perf_counter()
    final, seeds, config, meta, paths, config_missing = validate_inputs(args.data_root, class_idx, args.max_samples)
    n_samples = len(seeds)
    mean, basis, eigenvalues = load_statistics(args.data_root, class_idx, device)
    sigma_max = float(config.get("sigma_max", 80.0))
    ode_gain = probability_ode_gain(eigenvalues.cpu(), sigma_max).to(device=device, dtype=torch.float32)
    sqrt_eigenvalues = eigenvalues.clamp_min(0.0).sqrt()

    method_index = {method_id: index for index, method_id in enumerate(METHOD_IDS)}
    n_methods = len(METHOD_IDS)
    actual_count = np.zeros(n_samples, dtype=np.int16)
    predicted_count = np.zeros((n_methods, n_samples), dtype=np.int16)
    intersection_count = np.zeros_like(predicted_count)
    union_count = np.zeros_like(predicted_count)
    # Deterministic, class-specific CPU generator for the baseline Gaussian draws.
    baseline_seed = BASELINE_SEED_BASE + class_idx
    generator = torch.Generator(device="cpu").manual_seed(baseline_seed)

    for start in range(0, n_samples, args.batch_size):
        stop = min(start + args.batch_size, n_samples)
        actual = torch.from_numpy(np.asarray(final[start:stop], dtype=np.float32)).to(device)
        actual = actual.reshape(stop - start, -1)
        if not torch.isfinite(actual).all():
            raise ValueError(f"non-finite final images in rows [{start}, {stop})")
        actual_mask = ris_mask(actual, ALPHA)
        actual_count[start:stop] = actual_mask.sum(dim=(-2, -1)).to(torch.int16).cpu().numpy()

        # Linear prediction from the paired initial noise.
        noise = make_initial_noise(seeds[start:stop].tolist()).to(device)
        coefficients = (noise.mul(sigma_max).sub(mean.unsqueeze(0))) @ basis
        full_ode = (coefficients * ode_gain.unsqueeze(0)) @ basis.T
        full_ode.add_(mean.unsqueeze(0))
        record(ris_mask(full_ode, ALPHA), actual_mask, method_index["full_probability_ode"],
               start, stop, predicted_count, intersection_count, union_count)
        del noise, coefficients, full_ode

        # Baseline: independent Gaussian draw per sample, x = mean + U sqrt(L) eps.
        eps = torch.randn((stop - start, DIMENSION), generator=generator, dtype=torch.float32).to(device)
        gaussian = (eps * sqrt_eigenvalues.unsqueeze(0)) @ basis.T
        gaussian.add_(mean.unsqueeze(0))
        record(abs_mask_inclusive(gaussian, ALPHA), actual_mask, method_index["baseline_gaussian_abs"],
               start, stop, predicted_count, intersection_count, union_count)
        record(white_mask(gaussian, ALPHA), actual_mask, method_index["baseline_gaussian_white"],
               start, stop, predicted_count, intersection_count, union_count)
        del eps, gaussian, actual, actual_mask
        if stop == n_samples or stop % max(args.batch_size * 20, 1) == 0:
            print(f"[class {class_idx:03d}] {stop}/{n_samples} elapsed={time.perf_counter() - started:.1f}s", flush=True)

    output_path = args.results_root / "raw" / f"class_{class_idx:03d}.npz"
    atomic_savez(
        output_path,
        schema_version=np.asarray(1, dtype=np.int16),
        class_idx=np.asarray(class_idx, dtype=np.int32),
        seeds=seeds,
        alpha=np.asarray(ALPHA, dtype=np.float64),
        baseline_seed=np.asarray(baseline_seed, dtype=np.int64),
        method_ids=np.asarray(METHOD_IDS),
        actual_count=actual_count,
        predicted_count=predicted_count,
        intersection_count=intersection_count,
        union_count=union_count,
        ode_gain_top10=ode_gain[:10].cpu().numpy(),
    )
    summary = {
        "class_idx": class_idx,
        "n_samples": n_samples,
        "alpha": ALPHA,
        "baseline_seed": baseline_seed,
        "sigma_max": sigma_max,
        "config_missing_fallback_seeds": config_missing,
        "actual_mean_coverage": float(actual_count.mean() / N_PIXELS),
        "actual_cohort_sizes": {
            name: int(np.sum(actual_count >= math.ceil(cov * N_PIXELS))) if cov is not None else n_samples
            for name, cov, _ in COHORT_SPECS
        },
        "mean_predicted_coverage": {
            method_id: float(predicted_count[i].mean() / N_PIXELS) for i, method_id in enumerate(METHOD_IDS)
        },
        "source": {key: value for key, value in paths.items() if key != "class_dir"},
        "output": output_path,
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json(args.results_root / "summaries" / f"class_{class_idx:03d}.json", summary)
    del mean, basis, eigenvalues, ode_gain, sqrt_eigenvalues, final
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--classes", type=int, nargs="+")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.results_root = args.results_root.resolve()
    all_classes = discover_full_weight_classes(args.data_root) if args.classes is None else sorted(set(args.classes))
    if args.classes is None and len(all_classes) != 50:
        raise RuntimeError(f"expected exactly 50 full-weight classes, found {len(all_classes)}: {all_classes}")
    classes = all_classes[args.shard_id :: args.num_shards]
    device = resolve_device(args.device)
    args.results_root.mkdir(parents=True, exist_ok=True)
    atomic_json(args.results_root / "analysis_config.json", {
        "schema_version": 1,
        "data_root": args.data_root,
        "class_selection": f"classes with cfg_samples/cfg/{{{','.join(REQUIRED_WEIGHTS)}}}/final.npy",
        "classes": all_classes,
        "n_classes": len(all_classes),
        "evaluated_weight": "w1",
        "alpha": ALPHA,
        "actual_mask": "(|R| > alpha) AND (|G| > alpha) AND (|B| > alpha)",
        "methods": METHOD_SPECS,
        "baseline_seed": f"CPU torch.Generator seeded with {BASELINE_SEED_BASE} + class_idx",
        "cohorts": [{"id": c[0], "min_coverage": c[1], "label": c[2]} for c in COHORT_SPECS],
        "metric_aggregation": "mean of per-sample ratios over samples with nonzero denominator (sample-macro); pixel-pooled also stored",
    })
    print(f"[setup] device={device} shard={args.shard_id}/{args.num_shards} classes={classes}", flush=True)
    for class_idx in classes:
        raw = args.results_root / "raw" / f"class_{class_idx:03d}.npz"
        if raw.is_file() and not args.overwrite:
            print(f"[class {class_idx:03d}] complete, skipping", flush=True)
            continue
        summary = analyze_class(class_idx, args, device)
        print(f"[class {class_idx:03d}] done n={summary['n_samples']} elapsed={summary['elapsed_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
