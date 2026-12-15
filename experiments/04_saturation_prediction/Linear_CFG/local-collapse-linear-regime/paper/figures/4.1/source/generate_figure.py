#!/usr/bin/env python3
"""Generate the Section 4.1 projection-density and predictability figure."""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


HERE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.1/source/generate_figure.py').parent
DEFAULT_EDM_ROOT = HERE / "edm"
DEFAULT_OUTPUT_DIR = HERE.parent / "tmp"
N_PIXELS = 64 * 64
PRIMARY_ALPHA = 0.95
PRIMARY_TAU = 0.20
OUTPUT_DPI = 300
DENSITY_PIXELS = (1005, 939)
SUMMARY_DPI = 160

COLOR_ALL = "#707070"
COLOR_SEVERE = "#d62728"
COLOR_R2 = "#2673a9"
COLOR_NRMSE = "#c44e52"
COLOR_REFERENCE = "#333333"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_projection_data(edm_root: Path) -> tuple[np.ndarray, np.ndarray]:
    raw_root = (
        edm_root
        / "ris_and_initial_noise_correlation"
        / "results"
        / "projection_ris"
        / "raw"
    )
    paths = sorted(raw_root.glob("class_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No projection results found under {raw_root}")

    z_rows: list[np.ndarray] = []
    event_rows: list[np.ndarray] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            ranks = np.asarray(data["top_ranks"], dtype=np.int64)
            if not np.array_equal(ranks[:4], np.arange(1, 5)):
                raise ValueError(f"{path} does not contain u1 through u4")
            alphas = np.asarray(data["alphas"], dtype=np.float64)
            alpha_index = int(np.argmin(np.abs(alphas - PRIMARY_ALPHA)))
            if not math.isclose(
                float(alphas[alpha_index]), PRIMARY_ALPHA, abs_tol=1e-12
            ):
                raise ValueError(f"{path} lacks alpha={PRIMARY_ALPHA}")
            z_rows.append(np.asarray(data["z_top"][:, :4], dtype=np.float32))
            coverage = (
                np.asarray(data["absolute_count"][alpha_index], dtype=np.float32)
                / N_PIXELS
            )
            event_rows.append(coverage >= PRIMARY_TAU)

    z = np.concatenate(z_rows, axis=0)
    event = np.concatenate(event_rows, axis=0)
    return z, event


def style_full_frame(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#444444")
        spine.set_linewidth(0.7)


def draw_density_panel(
    ax: plt.Axes,
    values: np.ndarray,
    event: np.ndarray,
    rank: int,
    show_legend: bool,
) -> None:
    histogram_edges = np.linspace(-4.0, 4.0, 65)
    density_x = np.linspace(-4.0, 4.0, 500)
    normal_density = np.exp(-0.5 * density_x**2) / math.sqrt(2.0 * math.pi)

    ax.hist(
        values,
        bins=histogram_edges,
        density=True,
        color=COLOR_ALL,
        alpha=0.42,
        label="All samples",
    )
    ax.hist(
        values[event],
        bins=histogram_edges,
        density=True,
        histtype="step",
        linewidth=1.45,
        color=COLOR_SEVERE,
        label="Severe RIS",
    )
    ax.plot(
        density_x,
        normal_density,
        color=COLOR_REFERENCE,
        linestyle="--",
        linewidth=0.9,
    )
    ax.axvline(-2.0, color="0.58", linestyle=":", linewidth=0.75)
    ax.axvline(2.0, color="0.58", linestyle=":", linewidth=0.75)
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(0.0, 0.42)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_title(rf"$u_{{{rank}}}$", pad=2.5)
    ax.set_xlabel(rf"$z_{{{rank}}}$")
    ax.set_ylabel("Density")
    ax.xaxis.label.set_size(8.5)
    ax.yaxis.label.set_size(8.5)
    ax.tick_params(axis="both", labelsize=7.5, length=3.5, width=0.75)
    style_full_frame(ax)
    if show_legend:
        ax.legend(
            frameon=True,
            fontsize=6.2,
            handlelength=1.35,
            borderpad=0.25,
            labelspacing=0.25,
            loc="upper right",
        )


def new_exact_figure(pixels: tuple[int, int]) -> tuple[plt.Figure, plt.Axes]:
    width, height = pixels
    return plt.subplots(
        figsize=(width / OUTPUT_DPI, height / OUTPUT_DPI),
        dpi=OUTPUT_DPI,
        layout="constrained",
    )
def save_figure(
    fig: plt.Figure,
    output_dir: Path,
    name: str,
    pixels: tuple[int, int],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / name
    fig.savefig(
        stem.with_suffix(".png"),
        dpi=OUTPUT_DPI,
        bbox_inches=None,
        pad_inches=0,
    )
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches=None, pad_inches=0)
    plt.close(fig)
    print(f"[figure] {stem.with_suffix('.png')}", flush=True)


def load_summary_visualizer(edm_root: Path) -> ModuleType:
    source_path = edm_root / "eigenvectors_linearity" / "visualize_eigen_linearity.py"
    spec = importlib.util.spec_from_file_location(
        "eigenvectors_linearity_summary_source", source_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load plotting source from {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_summary_subplot(
    fig: plt.Figure,
    ax: plt.Axes,
    output_dir: Path,
    name: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox_inches = ax.get_tightbbox(renderer).transformed(
        fig.dpi_scale_trans.inverted()
    )
    stem = output_dir / name
    fig.savefig(
        stem.with_suffix(".png"),
        dpi=SUMMARY_DPI,
        bbox_inches=bbox_inches,
        pad_inches=0,
    )
    fig.savefig(
        stem.with_suffix(".pdf"),
        bbox_inches=bbox_inches,
        pad_inches=0,
    )
    print(f"[figure] {stem.with_suffix('.png')}", flush=True)


def generate_summary_subplots(edm_root: Path, output_dir: Path) -> None:
    source = load_summary_visualizer(edm_root)
    results_root = edm_root / "eigenvectors_linearity" / "results"
    class_ids, stacked, _ = source.load_all(results_root)
    original_finish = source.finish

    def save_target_subplots(fig: plt.Figure, _: Path) -> None:
        nrmse_axis = fig.axes[1]
        r2_axis = fig.axes[2]
        eigenvector_ticks = np.asarray([1, 10, 20, 30, 40, 50])
        eigenvector_labels = [f"$u_{{{rank}}}$" for rank in eigenvector_ticks]

        for axis in (nrmse_axis, r2_axis):
            axis.set_xlabel("Class-covariance eigenvector")
            axis.set_xticks(eigenvector_ticks, eigenvector_labels)
        nrmse_axis.set_ylabel("NRMSE")
        r2_axis.set_ylabel(r"$R^2$")

        fig.tight_layout()
        save_summary_subplot(
            fig, nrmse_axis, output_dir, "m1_sample_paired_error"
        )
        save_summary_subplot(fig, r2_axis, output_dir, "initial_alignment_r2")
        plt.close(fig)

    source.finish = save_target_subplots
    try:
        with plt.rc_context(matplotlib.rcParamsDefault):
            source.fig_summary(output_dir, class_ids, stacked)
    finally:
        source.finish = original_finish


def generate(edm_root: Path, output_dir: Path) -> None:
    z, event = load_projection_data(edm_root)

    for rank_index in range(4):
        fig, axis = new_exact_figure(DENSITY_PIXELS)
        draw_density_panel(
            axis,
            z[:, rank_index],
            event,
            rank_index + 1,
            show_legend=True,
        )
        save_figure(
            fig,
            output_dir,
            f"projection_density_u{rank_index + 1}",
            DENSITY_PIXELS,
        )

    generate_summary_subplots(edm_root, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edm-root", type=Path, default=DEFAULT_EDM_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_style()
    generate(args.edm_root.resolve(), args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
