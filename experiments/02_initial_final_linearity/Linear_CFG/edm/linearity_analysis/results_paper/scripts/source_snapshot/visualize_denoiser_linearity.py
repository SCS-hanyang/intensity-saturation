#!/usr/bin/env python3
"""Visualize paper-style denoiser linearity for all top-10 eigenvectors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize

from common import build_sigma_schedule
from run_shard import DEFAULT_RESULTS_ROOT
from visualize_results import add_panel_label, configure_style, save_figure, set_rank_ticks, set_step_ticks


EXPERIMENT_DIRNAME = "denoiser_linearity"


def load_aggregate(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].astype(np.float64) for key in data.files}


def run(args: argparse.Namespace) -> int:
    output_root = args.results_root / EXPERIMENT_DIRNAME
    with (output_root / "experiment_config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    sigmas = build_sigma_schedule(
        int(config["num_steps"]),
        float(config["sigma_min"]),
        float(config["sigma_max"]),
        float(config["rho"]),
    )[:-1]
    data = load_aggregate(output_root / "aggregate_metrics.npz")
    cosine = data["projected_cosine.mean"]
    nmse = data["projected_nmse.mean"]
    full_cosine = data["full_cosine.mean"]
    top_k = cosine.shape[1]
    steps = np.arange(cosine.shape[0])
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.95, top_k))

    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9), constrained_layout=True)
    cosine_min = max(-1.0, float(np.nanmin(cosine)))
    cosine_image = axes[0, 0].imshow(
        cosine.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="viridis",
        norm=Normalize(vmin=cosine_min, vmax=1.0),
    )
    set_step_ticks(axes[0, 0], sigmas, cosine.shape[0])
    set_rank_ticks(axes[0, 0], top_k)
    axes[0, 0].set_title("Projected linearity cosine")
    fig.colorbar(cosine_image, ax=axes[0, 0], label="Cosine LS (higher is more linear)")

    positive_nmse = nmse[nmse > 0]
    nmse_vmin = max(float(positive_nmse.min()) if positive_nmse.size else 1e-8, 1e-8)
    nmse_vmax = max(float(nmse.max()), nmse_vmin * 10)
    nmse_image = axes[0, 1].imshow(
        np.maximum(nmse.T, nmse_vmin),
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
        norm=LogNorm(vmin=nmse_vmin, vmax=nmse_vmax),
    )
    set_step_ticks(axes[0, 1], sigmas, nmse.shape[0])
    set_rank_ticks(axes[0, 1], top_k)
    axes[0, 1].set_title("Projected linearity NMSE")
    fig.colorbar(nmse_image, ax=axes[0, 1], label="NMSE (lower is more linear)")

    for rank, color in enumerate(colors):
        axes[1, 0].plot(steps, cosine[:, rank], color=color, label=f"rank {rank + 1}")
        axes[1, 1].plot(
            steps,
            np.maximum(nmse[:, rank], nmse_vmin),
            color=color,
            label=f"rank {rank + 1}",
        )
    axes[1, 0].plot(
        steps,
        full_cosine,
        color="black",
        linestyle="--",
        linewidth=2.0,
        label="full-image LS",
    )
    axes[1, 0].set_ylabel("Cosine LS")
    axes[1, 0].set_title("All eigenvector linearity curves")
    axes[1, 0].set_ylim(min(cosine_min, float(full_cosine.min())) - 0.01, 1.005)
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_ylabel("Projected NMSE")
    axes[1, 1].set_title("All eigenvector linearity-error curves")
    for ax in axes[1]:
        set_step_ticks(ax, sigmas, cosine.shape[0])
        ax.grid(alpha=0.22)
        ax.legend(title="Projection", ncol=2, fontsize=8)
    for label, ax in zip("ABCD", axes.flat):
        add_panel_label(ax, label)
    alpha = float(config["alpha"])
    beta = float(config["beta"])
    fig.suptitle(
        "Actual denoiser linearity by eigenvector "
        f"($\\alpha={alpha:.3f}$, $\\beta={beta:.3f}$; 100-class macro mean)"
    )
    figure_dir = output_root / "figures"
    save_figure(fig, figure_dir / "top10_denoiser_linearity")
    print(f"[done] denoiser-linearity figure: {figure_dir}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
