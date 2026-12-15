#!/usr/bin/env python3
"""Aggregate class-wise top-eigenvector denoiser linearity measurements."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Mapping

import numpy as np

from aggregate import aggregate_metric, flatten_aggregate
from common import build_sigma_schedule, save_json, save_npz
from run_shard import DEFAULT_RESULTS_ROOT


EXPERIMENT_DIRNAME = "denoiser_linearity"


def load_class_metrics(
    output_root: Path, classes: list[int], config_hash: str
) -> Dict[str, np.ndarray]:
    collected: Dict[str, list[np.ndarray]] = {}
    for class_idx in classes:
        path = output_root / "per_class" / f"class_{class_idx:03d}"
        marker = path / "complete.json"
        metrics_path = path / "metrics.npz"
        if not marker.is_file() or not metrics_path.is_file():
            raise FileNotFoundError(f"class {class_idx} is incomplete: {path}")
        with marker.open("r", encoding="utf-8") as handle:
            if json.load(handle).get("config_hash") != config_hash:
                raise RuntimeError(f"class {class_idx} has a stale config")
        with np.load(metrics_path, allow_pickle=False) as data:
            for key in data.files:
                collected.setdefault(key, []).append(data[key].astype(np.float64))
    expected = len(classes)
    missing = [key for key, values in collected.items() if len(values) != expected]
    if missing:
        raise RuntimeError(f"metric keys missing from some classes: {missing}")
    return {key: np.stack(values, axis=0) for key, values in collected.items()}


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
                elif array.ndim == 1:
                    for step, value in enumerate(array):
                        writer.writerow(
                            [metric_name, statistic, step, float(sigmas[step]), -1, float(value)]
                        )
                elif array.ndim == 2:
                    for step in range(array.shape[0]):
                        for rank in range(array.shape[1]):
                            writer.writerow(
                                [
                                    metric_name,
                                    statistic,
                                    step,
                                    float(sigmas[step]),
                                    rank + 1,
                                    float(array[step, rank]),
                                ]
                            )


def selected_summary(
    config: Mapping,
    sigmas: np.ndarray,
    aggregate: Mapping[str, Mapping[str, np.ndarray]],
) -> Dict:
    checkpoints = (80.0, 20.614060968247138, 8.281582220194846, 1.1742706466114932, 0.002)
    selected = {}
    for target_sigma in checkpoints:
        step = int(np.argmin(np.abs(sigmas - target_sigma)))
        rank_values = {}
        for rank in range(int(config["top_k"])):
            rank_values[f"rank_{rank + 1}"] = {
                "projected_cosine": float(aggregate["projected_cosine"]["mean"][step, rank]),
                "projected_nmse": float(aggregate["projected_nmse"]["mean"][step, rank]),
                "projected_sign_ls": float(
                    aggregate["projected_sign_ls"]["mean"][step, rank]
                ),
            }
        selected[f"step_{step:02d}"] = {
            "sigma": float(sigmas[step]),
            "full_cosine": float(aggregate["full_cosine"]["mean"][step]),
            "ranks": rank_values,
        }
    return {
        "num_classes": len(config["classes"]),
        "n_pairs_per_class": int(config["n_pairs"]),
        "alpha": float(config["alpha"]),
        "beta": float(config["beta"]),
        "checkpoints": selected,
    }


def run(args: argparse.Namespace) -> int:
    output_root = args.results_root / EXPERIMENT_DIRNAME
    config_path = output_root / "experiment_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config_hash = config["config_hash"]
    classes = [int(item) for item in config["classes"]]
    sigmas = build_sigma_schedule(
        int(config["num_steps"]),
        float(config["sigma_min"]),
        float(config["sigma_max"]),
        float(config["rho"]),
    )[:-1]
    class_metrics = load_class_metrics(output_root, classes, config_hash)
    aggregate: Dict[str, Dict[str, np.ndarray]] = {}
    rng = np.random.default_rng(args.bootstrap_seed)
    for metric_name, values in sorted(class_metrics.items()):
        aggregate[metric_name] = aggregate_metric(values, args.bootstrap, rng)
    save_npz(output_root / "aggregate_metrics.npz", **flatten_aggregate(aggregate))
    write_long_csv(output_root / "tables" / "aggregate_metrics.csv", aggregate, sigmas)
    save_json(
        output_root / "aggregate_metadata.json",
        {
            "num_classes": len(classes),
            "classes": classes,
            "n_pairs_per_class": int(config["n_pairs"]),
            "bootstrap_replicates": int(args.bootstrap),
            "bootstrap_seed": int(args.bootstrap_seed),
            "config_hash": config_hash,
        },
    )
    save_json(output_root / "summary.json", selected_summary(config, sigmas, aggregate))
    print(
        f"[done] aggregated {len(class_metrics)} metrics across {len(classes)} classes: {output_root}",
        flush=True,
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260826)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
