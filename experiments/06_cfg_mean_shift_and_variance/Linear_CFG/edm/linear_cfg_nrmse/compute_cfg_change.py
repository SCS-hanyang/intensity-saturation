#!/usr/bin/env python3
"""Measure eigenmode accuracy for the change from w=1 to guided sampling."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linear_cfg_nrmse/compute_cfg_change.py').parent
EDM_ROOT = SCRIPT_DIR.parent
RIS_ROOT = EDM_ROOT / "ris_and_initial_noise_correlation"
import sys

if str(RIS_ROOT) not in sys.path:
    sys.path.insert(0, str(RIS_ROOT))

from predict_cfg_ris_masks import (  # noqa: E402
    analytic_cfg_affines,
    exact_linear_cfg_heun_batch,
    load_mean,
    load_svd,
    validate_cached_cpc,
    validate_weight_inputs,
)
from ris_overlap_common import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    atomic_json,
    atomic_savez,
    build_sigma_schedule,
    make_initial_noise,
    resolve_device,
)


DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results_cfg_change"
DEFAULT_OPERATOR_CACHE = (
    RIS_ROOT / "results" / "cfg_ris" / "cfg_ris_mask_prediction" / "operator_cache"
)
DEFAULT_WEIGHTS = (2.0, 2.5, 3.0, 3.5, 5.0)
BASELINE_WEIGHT = 1.0


def parse_weights(text: str) -> tuple[float, ...]:
    values = tuple(float(token.strip()) for token in text.split(",") if token.strip())
    if len(values) == 0 or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("weights must be a nonempty unique list")
    if any(weight <= BASELINE_WEIGHT for weight in values):
        raise argparse.ArgumentTypeError("guided weights must exceed the w=1 baseline")
    return values


def weight_dir(weight: float) -> str:
    return f"w{weight:g}"


def discover_classes(data_root: Path, guided_weights: Sequence[float]) -> list[int]:
    all_weights = (BASELINE_WEIGHT, *guided_weights)
    output: list[int] = []
    for class_dir in data_root.glob("class_*"):
        suffix = class_dir.name.removeprefix("class_")
        if not class_dir.is_dir() or not suffix.isdigit():
            continue
        class_idx = int(suffix)
        required = [
            class_dir / "mean.pt",
            class_dir / "covariance.pt",
            class_dir / "cfg_samples" / "config.json",
        ]
        for weight in all_weights:
            root = class_dir / "cfg_samples" / "cfg" / weight_dir(weight)
            required.extend((root / "final.npy", root / "meta.json"))
        if all(path.is_file() for path in required):
            output.append(class_idx)
    return sorted(output)


@torch.inference_mode()
def analyze_class(
    class_idx: int,
    args: argparse.Namespace,
    device: torch.device,
    unconditional: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    all_weights = (BASELINE_WEIGHT, *args.weights)
    actual_arrays, seeds, config, weight_metadata = validate_weight_inputs(
        args.data_root, class_idx, all_weights, args.max_samples
    )
    sample_count = len(seeds)
    class_root = args.data_root / f"class_{class_idx}"
    conditional_mean_cpu = load_mean(class_root / "mean.pt")
    conditional_basis, conditional_values, conditional_payload = load_svd(
        class_root / "covariance.pt", device
    )
    conditional_mean = conditional_mean_cpu.to(device)

    delta_pc = (
        conditional_basis.T @ (conditional_mean - unconditional[0])
    ).to(device="cpu", dtype=torch.float64).numpy()
    lambda_c = conditional_values.to(device="cpu", dtype=torch.float64).numpy()
    operator_path = args.operator_cache / f"class_{class_idx:03d}.npz"
    lambda_uc, operator_source = validate_cached_cpc(
        operator_path, class_idx, lambda_c, delta_pc
    )

    num_steps = int(config.get("num_steps", 32))
    sigma_min = float(config.get("sigma_min", 0.002))
    sigma_max = float(config.get("sigma_max", 80.0))
    rho = float(config.get("rho", 7.0))
    schedule_cpu = build_sigma_schedule(num_steps, sigma_min, sigma_max, rho)
    schedule = schedule_cpu.to(device=device, dtype=torch.float32)
    all_weights_array = np.asarray(all_weights, dtype=np.float64)
    all_gammas = all_weights_array - 1.0

    top = args.num_components
    equation_gain, equation_shift = analytic_cfg_affines(
        lambda_c[:top],
        lambda_uc[:top],
        all_gammas,
        sigma_max,
        args.ode_integration_steps,
    )
    equation_gain_device = torch.from_numpy(equation_gain).to(
        device=device, dtype=torch.float32
    )
    equation_shift_device = torch.from_numpy(equation_shift).to(
        device=device, dtype=torch.float32
    )
    delta_device = torch.from_numpy(delta_pc[:top]).to(
        device=device, dtype=torch.float32
    )
    top_basis = conditional_basis[:, :top]
    weights_device = torch.as_tensor(
        all_weights, device=device, dtype=torch.float32
    )

    metric_shape = (len(args.weights), top)
    squared_error_heun = np.zeros(metric_shape, dtype=np.float64)
    squared_error_equation = np.zeros(metric_shape, dtype=np.float64)
    squared_gap = np.zeros(metric_shape, dtype=np.float64)
    target_energy = np.zeros(metric_shape, dtype=np.float64)
    target_sum = np.zeros(metric_shape, dtype=np.float64)
    heun_sum = np.zeros(metric_shape, dtype=np.float64)
    equation_sum = np.zeros(metric_shape, dtype=np.float64)

    started = time.perf_counter()
    for start in range(0, sample_count, args.batch_size):
        stop = min(start + args.batch_size, sample_count)
        batch_seeds = seeds[start:stop]
        noise = make_initial_noise(batch_seeds.tolist()).to(device)

        heun_images = exact_linear_cfg_heun_batch(
            noise,
            weights_device,
            schedule,
            (conditional_mean, conditional_basis, conditional_values),
            unconditional,
        )
        heun_coefficients = (
            heun_images - conditional_mean[None, None, :]
        ).reshape(-1, conditional_mean.numel()) @ top_basis
        heun_coefficients = heun_coefficients.reshape(
            len(all_weights), stop - start, top
        )
        heun_change = heun_coefficients[1:] - heun_coefficients[0:1]

        initial_coefficients = (
            noise.mul(sigma_max) - conditional_mean.unsqueeze(0)
        ) @ top_basis
        equation_coefficients = (
            initial_coefficients.unsqueeze(0) * equation_gain_device[:, None, :]
            + equation_shift_device[:, None, :] * delta_device[None, None, :]
        )
        equation_change = equation_coefficients[1:] - equation_coefficients[0:1]

        baseline_actual = torch.from_numpy(
            np.asarray(actual_arrays[0][start:stop], dtype=np.float32)
        ).to(device).reshape(stop - start, -1)
        baseline_coefficients = (
            baseline_actual - conditional_mean.unsqueeze(0)
        ) @ top_basis

        for weight_index, actual_array in enumerate(actual_arrays[1:]):
            guided_actual = torch.from_numpy(
                np.asarray(actual_array[start:stop], dtype=np.float32)
            ).to(device).reshape(stop - start, -1)
            guided_coefficients = (
                guided_actual - conditional_mean.unsqueeze(0)
            ) @ top_basis
            actual_change = guided_coefficients - baseline_coefficients
            heun_residual = heun_change[weight_index] - actual_change
            equation_residual = equation_change[weight_index] - actual_change
            predictor_gap = equation_change[weight_index] - heun_change[weight_index]

            target_energy[weight_index] += (
                actual_change.double().square().sum(dim=0).cpu().numpy()
            )
            squared_error_heun[weight_index] += (
                heun_residual.double().square().sum(dim=0).cpu().numpy()
            )
            squared_error_equation[weight_index] += (
                equation_residual.double().square().sum(dim=0).cpu().numpy()
            )
            squared_gap[weight_index] += (
                predictor_gap.double().square().sum(dim=0).cpu().numpy()
            )
            target_sum[weight_index] += actual_change.double().sum(dim=0).cpu().numpy()
            heun_sum[weight_index] += (
                heun_change[weight_index].double().sum(dim=0).cpu().numpy()
            )
            equation_sum[weight_index] += (
                equation_change[weight_index].double().sum(dim=0).cpu().numpy()
            )
            del (
                guided_actual,
                guided_coefficients,
                actual_change,
                heun_residual,
                equation_residual,
                predictor_gap,
            )

        del (
            noise,
            heun_images,
            heun_coefficients,
            heun_change,
            initial_coefficients,
            equation_coefficients,
            equation_change,
            baseline_actual,
            baseline_coefficients,
        )
        if stop == sample_count or stop % max(args.batch_size * 10, 1) == 0:
            print(
                f"[class {class_idx:03d}] {stop}/{sample_count} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )

    if np.any(target_energy <= 0) or not all(
        np.isfinite(array).all()
        for array in (
            squared_error_heun,
            squared_error_equation,
            squared_gap,
            target_energy,
        )
    ):
        raise FloatingPointError(f"invalid CFG-change metrics for class {class_idx}")

    nrmse_heun = np.sqrt(squared_error_heun / target_energy)
    nrmse_equation = np.sqrt(squared_error_equation / target_energy)
    nrmse_predictor_gap = np.sqrt(squared_gap / target_energy)
    output = args.results_root / "per_class" / f"class_{class_idx:03d}.npz"
    atomic_savez(
        output,
        schema_version=np.asarray(1, dtype=np.int16),
        class_idx=np.asarray(class_idx, dtype=np.int32),
        baseline_weight=np.asarray(BASELINE_WEIGHT, dtype=np.float64),
        weights=np.asarray(args.weights, dtype=np.float64),
        formula_gamma=np.asarray(args.weights, dtype=np.float64) - 1.0,
        ranks=np.arange(1, top + 1, dtype=np.int32),
        n_samples=np.asarray(sample_count, dtype=np.int32),
        squared_error_heun=squared_error_heun,
        squared_error_equation=squared_error_equation,
        squared_gap=squared_gap,
        target_energy=target_energy,
        target_sum=target_sum,
        heun_sum=heun_sum,
        equation_sum=equation_sum,
        nrmse_heun=nrmse_heun,
        nrmse_equation=nrmse_equation,
        nrmse_predictor_gap=nrmse_predictor_gap,
        lambda_c=lambda_c[:top],
        lambda_uc_projected=lambda_uc[:top],
        delta_pc=delta_pc[:top],
        equation_base_gain=equation_gain[0],
        equation_change_gain=equation_gain[1:] - equation_gain[0:1],
        equation_change_shift=equation_shift[1:] - equation_shift[0:1],
        sigma_schedule=schedule_cpu.numpy(),
    )

    elapsed = time.perf_counter() - started
    summary = {
        "class_idx": class_idx,
        "baseline_weight": BASELINE_WEIGHT,
        "weights": args.weights,
        "formula_gamma": np.asarray(args.weights) - 1.0,
        "num_components": top,
        "n_samples": sample_count,
        "seed_start": int(seeds[0]),
        "seed_end": int(seeds[-1]),
        "operator_source": operator_source,
        "mean_change_nrmse_heun": np.mean(nrmse_heun, axis=1),
        "mean_change_nrmse_equation": np.mean(nrmse_equation, axis=1),
        "elapsed_seconds": elapsed,
        "weight_metadata": weight_metadata,
        "output": output,
    }
    atomic_json(args.results_root / "status" / f"class_{class_idx:03d}.json", summary)

    del (
        conditional_payload,
        conditional_basis,
        conditional_values,
        conditional_mean,
        equation_gain_device,
        equation_shift_device,
        delta_device,
        top_basis,
        weights_device,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--operator-cache", type=Path, default=DEFAULT_OPERATOR_CACHE)
    parser.add_argument("--weights", type=parse_weights, default=DEFAULT_WEIGHTS)
    parser.add_argument("--num-components", type=int, default=100)
    parser.add_argument("--classes", type=int, nargs="+")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--ode-integration-steps", type=int, default=2048)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.results_root = args.results_root.resolve()
    args.operator_cache = args.operator_cache.resolve()
    if args.num_components < 1 or args.num_components > 12288:
        raise ValueError("num-components must satisfy 1 <= value <= 12288")
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("shard-id must satisfy 0 <= value < num-shards")
    if args.batch_size < 1 or args.ode_integration_steps < 128:
        raise ValueError("batch-size must be positive and ODE steps must be at least 128")

    discovered = discover_classes(args.data_root, args.weights)
    if len(discovered) != 47:
        raise ValueError(f"expected 47 complete classes and found {len(discovered)}")
    selected = discovered if args.classes is None else sorted(set(args.classes))
    missing = sorted(set(selected) - set(discovered))
    if missing:
        raise FileNotFoundError(f"classes lack the requested weight panel: {missing}")
    classes = selected[args.shard_id :: args.num_shards]
    device = resolve_device(args.device)
    args.results_root.mkdir(parents=True, exist_ok=True)

    uncond_mean_cpu = load_mean(args.data_root / "uncond" / "mean.pt")
    uncond_basis, uncond_values, uncond_payload = load_svd(
        args.data_root / "uncond" / "covariance.pt", device
    )
    unconditional = (uncond_mean_cpu.to(device), uncond_basis, uncond_values)
    atomic_json(
        args.results_root / "analysis_config.json",
        {
            "schema_version": 1,
            "data_root": args.data_root,
            "classes": discovered,
            "baseline_weight": BASELINE_WEIGHT,
            "weights": args.weights,
            "formula_gamma": np.asarray(args.weights) - 1.0,
            "num_components": args.num_components,
            "target": "paired nonlinear coefficient change u_ci^T(x_w-x_w1) at sigma_t=0",
            "nrmse": "sqrt(sum_n(predicted_change-actual_change)^2 / sum_n(actual_change)^2) per class, weight, and rank",
            "heun_predictor": "full linear-CFG Heun coefficient at w minus its w=1 coefficient",
            "equation_predictor": "Equation 66 CPC coefficient at w minus its gamma=0 coefficient",
            "guidance_mapping": "stored D_uc+w(D_c-D_uc) equals paper D_c+(w-1)(D_c-D_uc), so gamma=w-1",
            "operator_cache": args.operator_cache,
            "ode_integration_steps": args.ode_integration_steps,
        },
    )
    print(
        f"[setup] device={device} shard={args.shard_id}/{args.num_shards} "
        f"weights={args.weights} classes={classes}",
        flush=True,
    )
    for class_idx in classes:
        output = args.results_root / "per_class" / f"class_{class_idx:03d}.npz"
        status = args.results_root / "status" / f"class_{class_idx:03d}.json"
        if output.is_file() and status.is_file() and not args.overwrite:
            print(f"[class {class_idx:03d}] complete, skipping", flush=True)
            continue
        result = analyze_class(class_idx, args, device, unconditional)
        print(
            f"[class {class_idx:03d}] done elapsed={result['elapsed_seconds']:.1f}s",
            flush=True,
        )

    del uncond_payload, uncond_basis, uncond_values, unconditional
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
