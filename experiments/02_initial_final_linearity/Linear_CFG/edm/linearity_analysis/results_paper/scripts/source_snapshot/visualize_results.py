#!/usr/bin/env python3
"""Create paper-facing visualizations for the eigenmode linearity experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, SymLogNorm

from common import build_sigma_schedule


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/visualize_results.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].astype(np.float64) for key in data.files}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.titlesize": 15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )


def sigma_label(value: float) -> str:
    if value == 0:
        return "0"
    if value >= 10:
        return f"{value:.0f}"
    if value >= 1:
        return f"{value:.2g}"
    return f"{value:.1e}"


def set_step_ticks(ax: plt.Axes, sigmas: np.ndarray, length: int) -> None:
    candidates = np.asarray([0, 4, 8, 12, 16, 20, 24, 28, length - 1])
    ticks = np.unique(np.clip(candidates, 0, length - 1))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{step}\n{sigma_label(float(sigmas[step]))}" for step in ticks])
    ax.set_xlabel("EDM step $k$  /  $\\sigma_k$")


def set_rank_ticks(ax: plt.Axes, top_k: int) -> None:
    ax.set_yticks(np.arange(top_k))
    ax.set_yticklabels(np.arange(1, top_k + 1))
    ax.set_ylabel("Eigenvector rank")


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.09, 1.06, label, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")


def plot_log_heatmap(
    ax: plt.Axes,
    values: np.ndarray,
    sigmas: np.ndarray,
    title: str,
    vmin: float,
    vmax: float,
) -> matplotlib.image.AxesImage:
    image = ax.imshow(
        np.maximum(values.T, vmin),
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )
    set_step_ticks(ax, sigmas, values.shape[0])
    set_rank_ticks(ax, values.shape[1])
    ax.set_title(title)
    return image


def plot_delta_heatmap(
    ax: plt.Axes,
    values: np.ndarray,
    sigmas: np.ndarray,
    title: str,
    linthresh: float,
) -> matplotlib.image.AxesImage:
    vmax = max(float(np.nanmax(np.abs(values))), linthresh * 10)
    image = ax.imshow(
        values.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax, base=10),
    )
    set_step_ticks(ax, sigmas, values.shape[0])
    set_rank_ticks(ax, values.shape[1])
    ax.set_title(title)
    return image


def save_figure(fig: plt.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_similarity_heatmaps(
    fixed: Mapping[str, np.ndarray],
    dynamic: Mapping[str, np.ndarray],
    sigmas: np.ndarray,
    output_dir: Path,
) -> None:
    fixed_local = fixed["local_predictor.nrmse.mean"]
    dynamic_local = dynamic["local_predictor.full.nrmse.mean"]
    delta_local = dynamic["delta.local_predictor.nrmse_full_minus_fixed.mean"]
    fixed_free = fixed["free_trajectory.nrmse.mean"]
    dynamic_free = dynamic["free_trajectory.full.nrmse.mean"]
    delta_free = dynamic["delta.free_trajectory.nrmse_full_minus_fixed.mean"]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    local_vmax = max(float(fixed_local.max()), float(dynamic_local.max()))
    free_vmax = max(float(fixed_free.max()), float(dynamic_free.max()))
    image = plot_log_heatmap(
        axes[0, 0], fixed_local, sigmas, "Fixed mean: local denoiser NRMSE", 1e-4, local_vmax
    )
    plot_log_heatmap(
        axes[0, 1], dynamic_local, sigmas, "Dynamic mean: local denoiser NRMSE", 1e-4, local_vmax
    )
    fig.colorbar(image, ax=axes[0, :2], label="NRMSE (lower is better)", shrink=0.88)
    delta_image = plot_delta_heatmap(
        axes[0, 2], delta_local, sigmas, "Dynamic minus fixed: local NRMSE", 1e-3
    )
    fig.colorbar(delta_image, ax=axes[0, 2], label="$\\Delta$ NRMSE", shrink=0.88)
    image = plot_log_heatmap(
        axes[1, 0], fixed_free, sigmas, "Fixed mean: free trajectory NRMSE", 1e-4, free_vmax
    )
    plot_log_heatmap(
        axes[1, 1], dynamic_free, sigmas, "Dynamic mean: free trajectory NRMSE", 1e-4, free_vmax
    )
    fig.colorbar(image, ax=axes[1, :2], label="NRMSE (lower is better)", shrink=0.88)
    delta_image = plot_delta_heatmap(
        axes[1, 2], delta_free, sigmas, "Dynamic minus fixed: free NRMSE", 1e-4
    )
    fig.colorbar(delta_image, ax=axes[1, 2], label="$\\Delta$ NRMSE", shrink=0.88)
    for label, ax in zip("ABCDEF", axes.flat):
        add_panel_label(ax, label)
    fig.suptitle("Gaussian denoiser agreement by diffusion step and eigenvector")
    save_figure(fig, output_dir / "gaussian_similarity_heatmaps")


def plot_rankwise_curves(
    fixed: Mapping[str, np.ndarray],
    sigmas: np.ndarray,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    rank_colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, 10))
    convergence = fixed["convergence_to_final.nrmse.mean"]
    for rank, color in enumerate(rank_colors):
        label = f"rank {rank + 1}"
        axes[0].plot(
            np.arange(32),
            np.maximum(fixed["local_predictor.nrmse.mean"][:, rank], 1e-4),
            color=color,
            label=label,
        )
        axes[1].plot(
            np.arange(33),
            np.maximum(fixed["free_trajectory.nrmse.mean"][:, rank], 1e-4),
            color=color,
            label=label,
        )
        axes[2].plot(
            np.arange(33),
            np.maximum(convergence[:, rank], 1e-4),
            color=color,
            label=label,
        )
    for index, length in ((0, 32), (1, 33), (2, 33)):
        set_step_ticks(axes[index], sigmas, length)
        axes[index].set_yscale("log")
        axes[index].grid(alpha=0.22)
        add_panel_label(axes[index], chr(ord("A") + index))
        axes[index].legend(title="Rank", ncol=2, fontsize=8)
    axes[0].set_ylabel("Local denoiser NRMSE")
    axes[1].set_ylabel("Free trajectory NRMSE")
    axes[2].set_ylabel("NRMSE to final coefficient")
    axes[0].set_title("Local Gaussian agreement")
    axes[1].set_title("Free-running trajectory agreement")
    axes[2].set_title("Actual-model eigenmode convergence")
    fig.suptitle("Fixed-mean Gaussian denoiser: all top-10 eigenmodes (100-class macro mean)")
    save_figure(fig, output_dir / "rankwise_curves")


def persistent_crossing(curve: np.ndarray, threshold: float) -> int:
    persistent = np.logical_and.accumulate(np.asarray(curve <= threshold)[::-1])[::-1]
    found = np.flatnonzero(persistent)
    return int(found[0]) if found.size else int(curve.size - 1)


def plot_convergence(
    fixed: Mapping[str, np.ndarray], sigmas: np.ndarray, output_dir: Path
) -> list[dict[str, float | int]]:
    convergence = fixed["convergence_to_final.nrmse.mean"]
    top_k = convergence.shape[1]
    thresholds = (1.0, 0.5, 0.25, 0.1)
    crossings: list[dict[str, float | int]] = []
    for threshold in thresholds:
        for rank in range(top_k):
            step = persistent_crossing(convergence[:, rank], threshold)
            crossings.append(
                {"threshold": threshold, "rank": rank + 1, "step": step, "sigma": float(sigmas[step])}
            )
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    image = plot_log_heatmap(
        axes[0], convergence, sigmas, "Distance to final eigenmode coefficient", 1e-3, float(convergence.max())
    )
    fig.colorbar(image, ax=axes[0], label="NRMSE to final coefficient", shrink=0.88)
    threshold_colors = ("#542788", "#8073ac", "#1b7837", "#00441b")
    for threshold, color in zip(thresholds, threshold_colors):
        selected = [item for item in crossings if item["threshold"] == threshold]
        axes[1].plot(
            [int(item["rank"]) for item in selected],
            [int(item["step"]) for item in selected],
            marker="o",
            color=color,
            label=f"NRMSE $\\leq$ {threshold:g}",
        )
    axes[1].set_xticks(np.arange(1, top_k + 1))
    axes[1].set_xlabel("Eigenvector rank")
    axes[1].set_ylabel("First persistent step (lower is earlier)")
    axes[1].set_title("Convergence threshold crossing")
    axes[1].grid(alpha=0.22)
    axes[1].legend()
    for rank, color in ((0, "#2166ac"), (top_k - 1, "#b2182b")):
        mean = np.maximum(convergence[:, rank], 1e-4)
        low = np.maximum(fixed["convergence_to_final.nrmse.ci_low"][:, rank], 1e-4)
        high = np.maximum(fixed["convergence_to_final.nrmse.ci_high"][:, rank], 1e-4)
        axes[2].plot(np.arange(33), mean, color=color, label=f"rank {rank + 1}")
        axes[2].fill_between(np.arange(33), low, high, color=color, alpha=0.18)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("NRMSE to final coefficient")
    axes[2].set_title("95% class-bootstrap confidence interval")
    axes[2].grid(alpha=0.22)
    axes[2].legend()
    set_step_ticks(axes[2], sigmas, 33)
    for label, ax in zip("ABC", axes):
        add_panel_label(ax, label)
    fig.suptitle("How quickly each eigenvector component converges")
    save_figure(fig, output_dir / "eigenmode_convergence")
    return crossings


def write_outputs(
    output_dir: Path,
    crossings: list[dict[str, float | int]],
    fixed: Mapping[str, np.ndarray],
    dynamic: Mapping[str, np.ndarray],
    sigmas: np.ndarray,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "convergence_thresholds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("threshold", "rank", "step", "sigma"))
        writer.writeheader()
        writer.writerows(crossings)
    delta_local = dynamic["delta.local_predictor.nrmse_full_minus_fixed.mean"]
    delta_free = dynamic["delta.free_trajectory.nrmse_full_minus_fixed.mean"]
    maximum = np.unravel_index(np.argmax(delta_local), delta_local.shape)
    report = {
        "interpretation": "NRMSE is lower when agreement is stronger",
        "dynamic_local_improvement_fraction": float(np.mean(delta_local < 0)),
        "dynamic_free_improvement_fraction": float(np.mean(delta_free < 0)),
        "maximum_dynamic_local_nrmse_increase": {
            "value": float(delta_local[maximum]),
            "step": int(maximum[0]),
            "sigma": float(sigmas[maximum[0]]),
            "rank": int(maximum[1] + 1),
        },
        "fixed_local_nrmse_range": [
            float(fixed["local_predictor.nrmse.mean"].min()),
            float(fixed["local_predictor.nrmse.mean"].max()),
        ],
        "dynamic_local_nrmse_range": [
            float(dynamic["local_predictor.full.nrmse.mean"].min()),
            float(dynamic["local_predictor.full.nrmse.mean"].max()),
        ],
        "convergence_thresholds": crossings,
    }
    (output_dir / "visualization_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with (args.results_root / "experiment_config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    sigmas = build_sigma_schedule(
        int(config["num_steps"]), float(config["sigma_min"]), float(config["sigma_max"]), float(config["rho"])
    )
    fixed = load_npz(args.results_root / "gaussian_denoiser" / "aggregate_metrics.npz")
    dynamic = load_npz(args.results_root / "dynamic_gaussian_denoiser" / "aggregate_metrics.npz")
    output_dir = args.results_root / "figures"
    configure_style()
    plot_similarity_heatmaps(fixed, dynamic, sigmas, output_dir)
    plot_rankwise_curves(fixed, sigmas, output_dir)
    crossings = plot_convergence(fixed, sigmas, output_dir)
    write_outputs(output_dir, crossings, fixed, dynamic, sigmas)
    print(f"[done] visualizations: {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
