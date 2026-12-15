#!/usr/bin/env python3
"""Aggregate completed class results and build paper-facing tables and figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np

from common import build_sigma_schedule, save_json, save_npz


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/aggregate.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
VARIANTS = ("gaussian_denoiser", "dynamic_gaussian_denoiser")


def read_config(results_root: Path) -> Dict:
    path = results_root / "experiment_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing experiment config: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_variant_metrics(
    results_root: Path,
    variant: str,
    classes: Sequence[int],
    config_hash: str,
) -> Dict[str, np.ndarray]:
    collected: Dict[str, list[np.ndarray]] = {}
    for class_idx in classes:
        class_dir = results_root / variant / "per_class" / f"class_{class_idx:03d}"
        marker = class_dir / "complete.json"
        metrics_path = class_dir / "metrics.npz"
        if not marker.is_file() or not metrics_path.is_file():
            raise FileNotFoundError(f"class {class_idx} is incomplete for {variant}")
        with marker.open("r", encoding="utf-8") as handle:
            marker_data = json.load(handle)
        if marker_data.get("config_hash") != config_hash:
            raise RuntimeError(f"class {class_idx} has a stale config for {variant}")
        with np.load(metrics_path, allow_pickle=False) as data:
            for key in data.files:
                collected.setdefault(key, []).append(data[key].astype(np.float64))

    expected = len(classes)
    missing = [key for key, values in collected.items() if len(values) != expected]
    if missing:
        raise RuntimeError(f"metric keys missing from some classes: {missing[:10]}")
    return {key: np.stack(values, axis=0) for key, values in collected.items()}


def aggregate_metric(
    class_values: np.ndarray,
    bootstrap: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    class_std = (
        class_values.std(axis=0, ddof=1)
        if class_values.shape[0] > 1
        else np.zeros_like(class_values[0], dtype=np.float64)
    )
    result = {
        "mean": class_values.mean(axis=0),
        "std": class_std,
        "median": np.median(class_values, axis=0),
        "p10": np.percentile(class_values, 10, axis=0),
        "p90": np.percentile(class_values, 90, axis=0),
    }
    if bootstrap > 0:
        num_classes = class_values.shape[0]
        boot_mean = np.empty((bootstrap, *class_values.shape[1:]), dtype=np.float64)
        for index in range(bootstrap):
            sampled = rng.integers(0, num_classes, size=num_classes)
            boot_mean[index] = class_values[sampled].mean(axis=0)
        result["ci_low"] = np.percentile(boot_mean, 2.5, axis=0)
        result["ci_high"] = np.percentile(boot_mean, 97.5, axis=0)
        max_deviation = np.max(
            np.abs(boot_mean - result["mean"][None, ...]).reshape(bootstrap, -1),
            axis=1,
        )
        simultaneous_radius = float(np.percentile(max_deviation, 95))
        result["simultaneous_ci_low"] = result["mean"] - simultaneous_radius
        result["simultaneous_ci_high"] = result["mean"] + simultaneous_radius
        result["simultaneous_radius"] = np.asarray(simultaneous_radius)
    return result


def axis_for_shape(shape: Tuple[int, ...], sigmas: np.ndarray) -> np.ndarray:
    if len(shape) == 1:
        return np.asarray([-1], dtype=np.int64)
    length = shape[0]
    if length == sigmas.size:
        return sigmas
    if length == sigmas.size - 1:
        return sigmas[:-1]
    if length == sigmas.size - 2:
        return sigmas[1:-1]
    return np.arange(length, dtype=np.float64)


def write_long_csv(
    path: Path,
    aggregate: Mapping[str, Mapping[str, np.ndarray]],
    sigmas: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "statistic", "step", "sigma", "rank", "value"])
        for metric_name in sorted(aggregate):
            for statistic, values in aggregate[metric_name].items():
                array = np.asarray(values)
                if array.ndim == 0:
                    writer.writerow([metric_name, statistic, -1, "", -1, float(array)])
                    continue
                if array.ndim == 1:
                    for rank, value in enumerate(array, start=1):
                        writer.writerow([metric_name, statistic, -1, "", rank, float(value)])
                    continue
                if array.ndim != 2:
                    continue
                sigma_axis = axis_for_shape(array.shape, sigmas)
                for step in range(array.shape[0]):
                    sigma = float(sigma_axis[step])
                    for rank in range(array.shape[1]):
                        writer.writerow(
                            [metric_name, statistic, step, sigma, rank + 1, float(array[step, rank])]
                        )


def flatten_aggregate(aggregate: Mapping[str, Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    output: Dict[str, np.ndarray] = {}
    for metric_name, statistics in aggregate.items():
        for statistic, value in statistics.items():
            output[f"{metric_name}.{statistic}"] = np.asarray(value)
    return output


def plot_variant_summary(
    output_path: Path,
    sigmas: np.ndarray,
    fixed: Mapping[str, Mapping[str, np.ndarray]],
    dynamic: Mapping[str, Mapping[str, np.ndarray]],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib unavailable; figures skipped", flush=True)
        return

    rows = [
        (
            "Local denoiser agreement",
            "local_predictor.nrmse",
            "local_predictor.full.nrmse",
            "local_predictor.loo.nrmse",
            sigmas[:-1],
        ),
        (
            "Free-running trajectory agreement",
            "free_trajectory.nrmse",
            "free_trajectory.full.nrmse",
            "free_trajectory.loo.nrmse",
            sigmas,
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), squeeze=False)
    rank_choices = [0, min(1, fixed[rows[0][1]]["mean"].shape[1] - 1), -1]
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    for row, (title, fixed_key, full_key, loo_key, sigma_axis) in enumerate(rows):
        for rank_index, color in zip(rank_choices, colors):
            label_rank = rank_index + 1 if rank_index >= 0 else fixed[fixed_key]["mean"].shape[1]
            axes[row, 0].plot(
                sigma_axis,
                fixed[fixed_key]["mean"][:, rank_index],
                color=color,
                linestyle="--",
                label=f"fixed rank {label_rank}",
            )
            axes[row, 0].plot(
                sigma_axis,
                dynamic[full_key]["mean"][:, rank_index],
                color=color,
                label=f"dynamic-full rank {label_rank}",
            )
            axes[row, 1].plot(
                sigma_axis,
                dynamic[loo_key]["mean"][:, rank_index]
                - dynamic[full_key]["mean"][:, rank_index],
                color=color,
                label=f"rank {label_rank}",
            )
        axes[row, 0].set_title(title)
        axes[row, 0].set_ylabel("class-macro NRMSE")
        axes[row, 1].set_title("LOO minus all-seed mean")
        axes[row, 1].set_ylabel("NRMSE difference")
        for column in range(2):
            axes[row, column].set_xscale("symlog", linthresh=0.002)
            axes[row, column].invert_xaxis()
            axes[row, column].set_xlabel("sigma")
            axes[row, column].grid(alpha=0.2)
            axes[row, column].legend(fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def selected_summary(
    config: Mapping,
    sigmas: np.ndarray,
    fixed: Mapping[str, Mapping[str, np.ndarray]],
    dynamic: Mapping[str, Mapping[str, np.ndarray]],
) -> Dict:
    target = 8.281582220194846
    step = int(np.argmin(np.abs(sigmas[:-1] - target)))
    top_k = int(config["top_k"])
    entries = {}
    for rank_index in (0, top_k - 1):
        tag = f"rank_{rank_index + 1}"
        entries[tag] = {
            "fixed_local_nrmse": float(fixed["local_predictor.nrmse"]["mean"][step, rank_index]),
            "dynamic_full_local_nrmse": float(
                dynamic["local_predictor.full.nrmse"]["mean"][step, rank_index]
            ),
            "dynamic_loo_local_nrmse": float(
                dynamic["local_predictor.loo.nrmse"]["mean"][step, rank_index]
            ),
            "dynamic_full_minus_fixed": float(
                dynamic["delta.local_predictor.nrmse_full_minus_fixed"]["mean"][step, rank_index]
            ),
        }
    return {
        "num_classes": len(config["classes"]),
        "n_samples_per_class": int(config["n_samples"]),
        "top_k": top_k,
        "selected_step": step,
        "selected_sigma": float(sigmas[step]),
        "selected_metrics": entries,
    }


def run(args: argparse.Namespace) -> int:
    config_wrapper = read_config(args.results_root)
    config_hash = config_wrapper["config_hash"]
    classes = [int(item) for item in config_wrapper["classes"]]
    sigmas = build_sigma_schedule(
        int(config_wrapper["num_steps"]),
        float(config_wrapper["sigma_min"]),
        float(config_wrapper["sigma_max"]),
        float(config_wrapper["rho"]),
    )
    all_aggregates: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for variant_index, variant in enumerate(VARIANTS):
        class_metrics = load_variant_metrics(args.results_root, variant, classes, config_hash)
        aggregate: Dict[str, Dict[str, np.ndarray]] = {}
        rng = np.random.default_rng(args.bootstrap_seed + variant_index)
        for metric_name, values in sorted(class_metrics.items()):
            aggregate[metric_name] = aggregate_metric(values, args.bootstrap, rng)
        all_aggregates[variant] = aggregate
        variant_root = args.results_root / variant
        save_npz(variant_root / "aggregate_metrics.npz", **flatten_aggregate(aggregate))
        write_long_csv(variant_root / "tables" / "aggregate_metrics.csv", aggregate, sigmas)
        save_json(
            variant_root / "aggregate_metadata.json",
            {
                "variant": variant,
                "num_classes": len(classes),
                "classes": classes,
                "bootstrap_replicates": args.bootstrap,
                "bootstrap_seed": args.bootstrap_seed + variant_index,
                "config_hash": config_hash,
            },
        )
        print(f"[aggregate] {variant}: {len(class_metrics)} metric arrays", flush=True)

    fixed = all_aggregates["gaussian_denoiser"]
    dynamic = all_aggregates["dynamic_gaussian_denoiser"]
    plot_variant_summary(
        args.results_root / "dynamic_gaussian_denoiser" / "figures" / "fixed_vs_dynamic_summary.png",
        sigmas,
        fixed,
        dynamic,
    )
    save_json(args.results_root / "summary.json", selected_summary(config_wrapper, sigmas, fixed, dynamic))
    print(f"[done] aggregate outputs: {args.results_root}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260825)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
