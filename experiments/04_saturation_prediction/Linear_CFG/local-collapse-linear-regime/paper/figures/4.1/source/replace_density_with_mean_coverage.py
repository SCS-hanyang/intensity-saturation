"""Replace panel contents after the overview layout has been finalized."""

from pathlib import Path

import numpy as np
from matplotlib.ticker import StrMethodFormatter


RANDOM_DIRECTION_SEED = 20260910


def random_projections(seed_values):
    """Project reproduced initial noise onto one isotropic random unit vector."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(RANDOM_DIRECTION_SEED)
    direction = torch.randn((3, 64, 64), generator=generator).reshape(-1)
    direction /= torch.linalg.vector_norm(direction)
    np.testing.assert_allclose(float(direction.norm()), 1.0, atol=1e-6)
    values = np.empty(len(seed_values), dtype=np.float32)
    for index, seed in enumerate(seed_values):
        generator.manual_seed(int(seed))
        noise = torch.randn((3, 64, 64), generator=generator).reshape(-1)
        values[index] = torch.dot(noise, direction).item()
    return values


def replace_panels(axes, gap=0.0):
    root = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.1/source/replace_density_with_mean_coverage.py').parents[5] / "edm/ris_and_initial_noise_correlation/results/raw"
    projections, coverages = [], []
    random_by_seed = {}
    for path in sorted(root.glob("class_*.npz")):
        with np.load(path) as data:
            alpha_index = int(np.argmin(np.abs(data["alphas"] - 0.95)))
            np.testing.assert_allclose(data["alphas"][alpha_index], 0.95)
            seeds = data["seed_values"]
            seed_key = tuple(seeds.tolist())
            if seed_key not in random_by_seed:
                random_by_seed[seed_key] = random_projections(seeds)
            projections.append(np.column_stack((
                data["z_top"][:, :2].astype(np.float32), random_by_seed[seed_key],
            )))
            coverages.append(data["absolute_count"][alpha_index].astype(np.float64) / 4096)
    z = np.concatenate(projections)
    coverage = np.concatenate(coverages)
    edges = np.linspace(-4, 4, 65)
    red = "#d62728"
    legend_handles = None
    original_positions = [axis.get_position().frozen() for axis in axes]
    # Reserve figure width for the exterior right-axis tick labels.
    width_reduction = 0.012
    left = original_positions[0].x0
    total_width = original_positions[-1].x1 - 2 * width_reduction - left
    panel_width = total_width / 3
    total_width += 2 * gap
    figure = axes[0].figure
    extra = figure.add_axes(original_positions[-1].bounds)
    extra.tick_params(axis="both", labelsize=4.2, length=2.2, width=0.55, pad=0.8)
    extra.set_yticks([])
    extra.xaxis.label.set_size(axes[0].xaxis.label.get_size())
    extra.xaxis.labelpad = axes[0].xaxis.labelpad
    axes.append(extra)
    titles = (r"$u_1$", r"$u_2$", r"$u_{\mathrm{rand}}$")
    xlabels = (r"$z_1$", r"$z_2$", r"$z_{\mathrm{rand}}$")
    for index, axis in enumerate(axes):
        original = original_positions[0]
        position = [left + index * (panel_width + gap), original.y0,
                    panel_width, original.height]
        for artist in list(axis.patches) + list(axis.lines) + list(axis.collections):
            artist.remove()
        if axis.get_legend() is not None:
            axis.get_legend().remove()
        values = z[:, index]
        counts = np.histogram(values, bins=edges)[0]
        sums = np.histogram(values, bins=edges, weights=coverage)[0]
        means = np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0)
        density = counts / (len(values) * np.diff(edges))
        grey = axis.stairs(density, edges, fill=True, color="#707070", alpha=0.35)
        x = np.linspace(-4, 4, 500)
        axis.plot(x, np.exp(-x*x/2) / np.sqrt(2*np.pi), "--", color="0.2", linewidth=0.9)
        axis.set_xlim(-3.5, 3.5)
        axis.set_xticks([-3, -1.5, 0, 1.5, 3])
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        for label in axis.get_xticklabels():
            label.set_horizontalalignment("center")
        axis.set_ylim(0, 0.43)
        axis.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.set_axisbelow(True)
        axis.grid(axis="y", linestyle="--", color="0.75", linewidth=0.5)
        axis.set_xlabel(xlabels[index], fontsize=8.7)
        axis.set_title(titles[index], fontsize=8.7, pad=3.5)
        axis.set_ylabel("")
        right = axis.twinx()
        # Set tick visibility after twinx configures the primary y axis.
        axis.tick_params(axis="y", which="both", left=index == 0,
                         labelleft=index == 0, right=False, labelright=False)
        right.tick_params(axis="y", which="both", left=False, labelleft=False,
                          right=index == len(axes) - 1,
                          labelright=index == len(axes) - 1)
        step = right.stairs(means, edges, baseline=None, color=red, linewidth=1.1)
        mean_line = right.axhline(coverage.mean(), color=red, linestyle="--", linewidth=0.75)
        right.set_ylim(0, 0.86)
        right.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        right.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        right.tick_params(axis="y", colors=red, labelsize=4.2, length=2.2,
                          width=0.55, direction="out", pad=1.2)
        for spine in axis.spines.values():
            spine.set_linewidth(0.55)
            spine.set_color("black")
            spine.set_visible(True)
        # Separated panels each retain their own right frame edge.
        axis.spines["right"].set_visible(gap > 0)
        # Draw each frame edge once across the two overlaid axes.
        for spine in right.spines.values():
            spine.set_linewidth(0.55)
            spine.set_visible(False)
        if index < len(axes) - 1:
            right.tick_params(axis="y", right=False, labelright=False)
            right.spines["right"].set_visible(False)
        else:
            axis.spines["right"].set_visible(False)
            right.spines["right"].set_visible(True)
            right.spines["right"].set_color("black")
        axis.set_position(position)
        right.set_position(position)
        np.testing.assert_allclose(axis.get_position().bounds, position, atol=1e-12)
        legend_handles = [grey, step, mean_line]
        print(f"[panel d] {titles[index]}: bounds={position}, mean={coverage.mean():.12f}")
    axes[0].legend(legend_handles,
                   [r"$p(z_i)$", r"$\mathbb{E}[\mathrm{Sat.Area}\mid Z_i=z]$", r"$\mathbb{E}[\mathrm{Sat.Area}]$"],
                   loc="lower center", bbox_to_anchor=(
                       left + total_width / 2,
                       original.y0 + 1.10 * original.height,
                   ), bbox_transform=figure.transFigure, ncol=3,
                   frameon=False, fontsize=6.2, handlelength=1.5,
                   columnspacing=1.2, borderaxespad=0)
