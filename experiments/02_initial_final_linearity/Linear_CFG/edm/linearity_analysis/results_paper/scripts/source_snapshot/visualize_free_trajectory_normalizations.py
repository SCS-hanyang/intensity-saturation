#!/usr/bin/env python3
"""Compare four rank-wise normalizations of fixed-Gaussian trajectory RMSE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import EPS, build_sigma_schedule, save_npz
from run_shard import DEFAULT_RESULTS_ROOT
from visualize_results import add_panel_label, configure_style, save_figure, set_step_ticks


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].astype(np.float64) for key in data.files}


def class_normalizations(
    results_root: Path, classes: list[int], sigmas: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    std_normalized = []
    ve_normalized = []
    for class_idx in classes:
        tag = f"class_{class_idx:03d}"
        metrics = load_npz(
            results_root / "gaussian_denoiser" / "per_class" / tag / "metrics.npz"
        )
        with np.load(
            results_root / "_shared" / "per_class" / tag / "basis.npz",
            allow_pickle=False,
        ) as basis:
            eigenvalues = basis["eigenvalues"].astype(np.float64)
        rmse = metrics["free_trajectory.rmse_over_sqrt_lambda"] * np.sqrt(
            np.maximum(eigenvalues, EPS)
        )[None, :]
        rms_actual = metrics["free_trajectory.rms_actual"]
        mean_actual = metrics["mean_path.actual"]
        std_actual = np.sqrt(np.maximum(rms_actual**2 - mean_actual**2, EPS))
        std_normalized.append(rmse / std_actual)
        ve_scale = np.sqrt(
            np.maximum(eigenvalues[None, :] + sigmas[:, None] ** 2, EPS)
        )
        ve_normalized.append(rmse / ve_scale)
    return np.stack(std_normalized, axis=0), np.stack(ve_normalized, axis=0)


def run(args: argparse.Namespace) -> int:
    results_root = args.results_root
    with (results_root / "experiment_config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    classes = [int(item) for item in config["classes"]]
    sigmas = build_sigma_schedule(
        int(config["num_steps"]),
        float(config["sigma_min"]),
        float(config["sigma_max"]),
        float(config["rho"]),
    )
    aggregate = load_npz(results_root / "gaussian_denoiser" / "aggregate_metrics.npz")
    rms_normalized = aggregate["free_trajectory.nrmse.mean"]
    lambda_normalized = aggregate["free_trajectory.rmse_over_sqrt_lambda.mean"]
    std_by_class, ve_by_class = class_normalizations(results_root, classes, sigmas)
    std_normalized = std_by_class.mean(axis=0)
    ve_normalized = ve_by_class.mean(axis=0)

    output_dir = results_root / "figures"
    save_npz(
        output_dir / "free_trajectory_normalizations.npz",
        sigma=sigmas,
        rmse_over_actual_rms=rms_normalized,
        rmse_over_actual_std=std_normalized,
        rmse_over_sqrt_lambda=lambda_normalized,
        rmse_over_sqrt_lambda_plus_sigma2=ve_normalized,
        rmse_over_actual_std_p10=np.percentile(std_by_class, 10, axis=0),
        rmse_over_actual_std_p90=np.percentile(std_by_class, 90, axis=0),
        rmse_over_sqrt_lambda_plus_sigma2_p10=np.percentile(ve_by_class, 10, axis=0),
        rmse_over_sqrt_lambda_plus_sigma2_p90=np.percentile(ve_by_class, 90, axis=0),
    )

    panels = (
        (
            rms_normalized,
            "RMSE / actual RMS",
            "Empirical relative error; includes mean drift",
        ),
        (
            std_normalized,
            "RMSE / actual standard deviation",
            "Empirical spread normalization; mean removed",
        ),
        (
            lambda_normalized,
            r"RMSE / $\sqrt{\lambda_i}$",
            "Clean class-PC standard deviation",
        ),
        (
            ve_normalized,
            r"RMSE / $\sqrt{\lambda_i + \sigma_k^2}$",
            "VE theoretical step-wise standard deviation",
        ),
    )
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9), constrained_layout=True)
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.95, 10))
    steps = np.arange(sigmas.size)
    for panel_index, (ax, (values, title, subtitle)) in enumerate(zip(axes.flat, panels)):
        for rank, color in enumerate(colors):
            ax.plot(
                steps,
                np.maximum(values[:, rank], 1e-5),
                color=color,
                label=f"rank {rank + 1}",
            )
        ax.set_yscale("log")
        ax.set_ylabel("Normalized free-trajectory RMSE")
        ax.set_title(f"{title}\n{subtitle}")
        set_step_ticks(ax, sigmas, sigmas.size)
        ax.grid(alpha=0.22)
        ax.legend(title="Rank", ncol=2, fontsize=8)
        add_panel_label(ax, chr(ord("A") + panel_index))
    fig.suptitle("Fixed-Gaussian free-trajectory error under four normalization choices")
    save_figure(fig, output_dir / "free_trajectory_normalizations")
    print(f"[done] free-trajectory normalization figure: {output_dir}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
