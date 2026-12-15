#!/usr/bin/env python3
"""Plot total and observed RIS pixel mass over initial-noise projections."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_projection_ris_pixel_mass.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_OUTPUT_STEM = (
    DEFAULT_RESULTS_ROOT / "figures" / "main_projection_ris_pixel_mass"
)
N_SPATIAL_PIXELS = 64 * 64
PRIMARY_ALPHA = 0.95
HISTOGRAM_EDGES = np.linspace(-4.0, 4.0, 65)

COLOR_ALL_PIXELS = "#bdbdbd"
COLOR_RIS_PIXELS = "#d62728"
COLOR_OUTLINE = "#4d4d4d"


def load_pixel_counts(
    results_root: Path,
    alpha: float,
    n_ranks: int,
    pixels_per_sample: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load sample projections and the corresponding observed RIS-pixel counts."""
    paths = sorted((results_root / "raw").glob("class_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no raw files under {results_root / 'raw'}")

    expected_ranks = np.arange(1, n_ranks + 1, dtype=np.int64)
    z_rows: list[np.ndarray] = []
    ris_count_rows: list[np.ndarray] = []

    for path in paths:
        with np.load(path) as data:
            ranks = data["top_ranks"].astype(np.int64)
            if ranks.size < n_ranks or not np.array_equal(
                ranks[:n_ranks], expected_ranks
            ):
                raise ValueError(
                    f"{path} does not contain consecutive top ranks 1--{n_ranks}"
                )

            alphas = data["alphas"].astype(np.float64)
            alpha_index = int(np.argmin(np.abs(alphas - alpha)))
            if not math.isclose(float(alphas[alpha_index]), alpha, abs_tol=1e-12):
                raise ValueError(f"{path} lacks alpha={alpha}")

            z_values = data["z_top"][:, :n_ranks].astype(np.float64)
            ris_counts = data["absolute_count"][alpha_index].astype(np.float64)
            if z_values.shape[0] != ris_counts.size:
                raise ValueError(
                    f"sample-count mismatch in {path}: "
                    f"z={z_values.shape[0]}, RIS={ris_counts.size}"
                )
            if np.any((ris_counts < 0) | (ris_counts > pixels_per_sample)):
                raise ValueError(
                    f"RIS counts in {path} fall outside [0, {pixels_per_sample}]"
                )

            z_rows.append(z_values)
            ris_count_rows.append(ris_counts)

    z = np.concatenate(z_rows, axis=0)
    ris_counts = np.concatenate(ris_count_rows, axis=0)
    print(
        f"[load] classes={len(paths)} samples={z.shape[0]:,} "
        f"ranks={n_ranks} pixels_per_sample={pixels_per_sample:,} "
        f"mean_RIS_coverage={ris_counts.mean() / pixels_per_sample:.6f}",
        flush=True,
    )
    return expected_ranks, z, ris_counts


def normalized_pixel_mass(
    z_values: np.ndarray,
    ris_counts: np.ndarray,
    edges: np.ndarray,
    pixels_per_sample: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return all-pixel and RIS-pixel mass per unit z for each histogram bin.

    Every sample contributes ``pixels_per_sample`` to the all-pixel histogram and
    its observed RIS count to the red histogram. Both use the same denominator,
    so their height ratio in a bin is exactly that bin's mean RIS coverage.
    """
    widths = np.diff(edges)
    if not np.allclose(widths, widths[0]):
        raise ValueError("pixel-mass density requires equal-width bins")

    sample_count, _ = np.histogram(z_values, bins=edges)
    ris_count, _ = np.histogram(z_values, bins=edges, weights=ris_counts)
    denominator = z_values.size * pixels_per_sample * widths
    all_pixel_mass = sample_count * pixels_per_sample / denominator
    ris_pixel_mass = ris_count / denominator
    if np.any(ris_pixel_mass > all_pixel_mass + 1e-12):
        raise ValueError("RIS pixel mass exceeds total pixel mass in a bin")
    return all_pixel_mass, ris_pixel_mass


def plot_pixel_mass(
    output_stem: Path,
    ranks: np.ndarray,
    z: np.ndarray,
    ris_counts: np.ndarray,
    alpha: float,
    pixels_per_sample: int,
) -> None:
    """Create the combined distribution-and-RIS-area figure."""
    figure, axes = plt.subplots(
        1,
        len(ranks),
        figsize=(3.35 * len(ranks), 3.75),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]
    widths = np.diff(HISTOGRAM_EDGES)
    density_x = np.linspace(HISTOGRAM_EDGES[0], HISTOGRAM_EDGES[-1], 500)
    normal_density = np.exp(-0.5 * density_x**2) / math.sqrt(2.0 * math.pi)

    for rank_index, (rank, axis) in enumerate(zip(ranks, axes, strict=True)):
        all_mass, ris_mass = normalized_pixel_mass(
            z[:, rank_index],
            ris_counts,
            HISTOGRAM_EDGES,
            pixels_per_sample,
        )

        non_ris_mass = all_mass - ris_mass
        axis.bar(
            HISTOGRAM_EDGES[:-1],
            non_ris_mass,
            width=widths,
            align="edge",
            color=COLOR_ALL_PIXELS,
            edgecolor="none",
            zorder=1,
        )
        axis.bar(
            HISTOGRAM_EDGES[:-1],
            ris_mass,
            bottom=non_ris_mass,
            width=widths,
            align="edge",
            color=COLOR_RIS_PIXELS,
            edgecolor="none",
            zorder=2,
        )
        axis.stairs(
            all_mass,
            HISTOGRAM_EDGES,
            color=COLOR_OUTLINE,
            linewidth=0.9,
            zorder=3,
        )
        axis.plot(
            density_x,
            normal_density,
            color=COLOR_OUTLINE,
            linestyle="--",
            linewidth=1.15,
            zorder=4,
        )
        axis.axvline(-2.0, color="0.55", linestyle=":", linewidth=0.9)
        axis.axvline(2.0, color="0.55", linestyle=":", linewidth=0.9)
        axis.set_xlim(HISTOGRAM_EDGES[0], HISTOGRAM_EDGES[-1])
        axis.set_ylim(0.0, 0.43)
        axis.set_title(rf"$u_{{{int(rank)}}}$", fontsize=13)
        axis.set_xlabel(r"$z_i=u_i^\top x_T/\sigma_T$")
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(direction="out")

    axes[0].set_ylabel("normalized pixel mass density")
    legend_handles = [
        Patch(
            facecolor=COLOR_ALL_PIXELS,
            edgecolor="none",
            label="non-RIS pixels",
        ),
        Patch(
            facecolor=COLOR_RIS_PIXELS,
            edgecolor="none",
            label=rf"observed RIS pixels ($\alpha={alpha:g}$)",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_OUTLINE,
            linestyle="-",
            linewidth=1.15,
            label=f"all-pixel total ({pixels_per_sample:,} per sample)",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_OUTLINE,
            linestyle="--",
            linewidth=1.15,
            label=r"$\mathcal{N}(0,1)$",
        ),
    ]
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    figure.suptitle(
        "Initial-noise projection and observed RIS pixel mass\n"
        "Each sample contributes all spatial pixels; red caps are the pixels "
        "that actually exhibit RIS (no 20% sample threshold)",
        y=1.04,
        fontsize=14,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.83))

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=220, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {png_path}", flush=True)
    print(f"[figure] {pdf_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument("--alpha", type=float, default=PRIMARY_ALPHA)
    parser.add_argument("--n-ranks", type=int, default=5)
    parser.add_argument(
        "--pixels-per-sample",
        type=int,
        default=N_SPATIAL_PIXELS,
        help="number of binary spatial-mask pixels contributed by every sample",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.n_ranks < 1 or args.pixels_per_sample < 1:
        raise ValueError("rank and pixel counts must be positive")
    ranks, z, ris_counts = load_pixel_counts(
        args.results_root.resolve(),
        args.alpha,
        args.n_ranks,
        args.pixels_per_sample,
    )
    plot_pixel_mass(
        args.output_stem.resolve(),
        ranks,
        z,
        ris_counts,
        args.alpha,
        args.pixels_per_sample,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
