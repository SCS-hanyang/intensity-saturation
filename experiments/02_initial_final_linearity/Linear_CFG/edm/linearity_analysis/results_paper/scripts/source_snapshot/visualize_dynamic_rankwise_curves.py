#!/usr/bin/env python3
"""Plot dynamic-mean rank-wise NRMSE curves for all top-10 eigenvectors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import build_sigma_schedule
from run_shard import DEFAULT_RESULTS_ROOT
from visualize_results import add_panel_label, configure_style, save_figure, set_step_ticks


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].astype(np.float64) for key in data.files}


def run(args: argparse.Namespace) -> int:
    with (args.results_root / "experiment_config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    sigmas = build_sigma_schedule(
        int(config["num_steps"]),
        float(config["sigma_min"]),
        float(config["sigma_max"]),
        float(config["rho"]),
    )
    metrics = load_npz(
        args.results_root / "dynamic_gaussian_denoiser" / "aggregate_metrics.npz"
    )
    local = metrics["local_predictor.full.nrmse.mean"]
    free = metrics["free_trajectory.full.nrmse.mean"]
    convergence = metrics["convergence_to_final.nrmse.mean"]
    top_k = local.shape[1]

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, top_k))
    for rank, color in enumerate(colors):
        label = f"rank {rank + 1}"
        axes[0].plot(
            np.arange(local.shape[0]),
            np.maximum(local[:, rank], 1e-4),
            color=color,
            label=label,
        )
        axes[1].plot(
            np.arange(free.shape[0]),
            np.maximum(free[:, rank], 1e-4),
            color=color,
            label=label,
        )
        axes[2].plot(
            np.arange(convergence.shape[0]),
            np.maximum(convergence[:, rank], 1e-4),
            color=color,
            label=label,
        )
    for index, length in ((0, local.shape[0]), (1, free.shape[0]), (2, convergence.shape[0])):
        set_step_ticks(axes[index], sigmas, length)
        axes[index].set_yscale("log")
        axes[index].grid(alpha=0.22)
        axes[index].legend(title="Rank", ncol=2, fontsize=8)
        add_panel_label(axes[index], chr(ord("A") + index))
    axes[0].set_ylabel("Local denoiser NRMSE")
    axes[1].set_ylabel("Free trajectory NRMSE")
    axes[2].set_ylabel("NRMSE to final coefficient")
    axes[0].set_title("Local dynamic-Gaussian agreement")
    axes[1].set_title("Dynamic-Gaussian free trajectory")
    axes[2].set_title("Actual-model eigenmode convergence")
    fig.suptitle(
        "Dynamic-mean Gaussian denoiser: all top-10 eigenmodes "
        "(all-seed mean; 100-class macro mean)"
    )
    output_dir = args.results_root / "figures"
    save_figure(fig, output_dir / "rankwise_curves_dynamic_mean")
    print(f"[done] dynamic-mean rankwise figure: {output_dir}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
