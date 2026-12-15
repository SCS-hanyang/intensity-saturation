#!/usr/bin/env python3
"""Generate the ICLR-width Section 4.1 overview figure."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

import generate_figure as projection_source


HERE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.1/source/generate_iclr_composite.py').parent
EDM_ROOT = HERE / "edm"
RIS_SAMPLE_DIR = HERE.parent / "source_images"
OUTPUT_STEM = HERE.parent / "tmp" / "ris_projection_linearity_overview"

ICLR_TEXT_WIDTH_IN = 5.5
FIGURE_HEIGHT_IN = 4.45
OUTPUT_DPI = 300

SAMPLE_FILES = (
    "01_class_064_seed_5871.png",
    "03_class_429_seed_4073.png",
    "05_class_817_seed_7601.png",
    "07_class_456_seed_4073.png",
    "12_class_258_seed_4073.png",
    "14_class_408_seed_1164.png",
)


def load_summary_visualizer() -> ModuleType:
    source_path = EDM_ROOT / "eigenvectors_linearity" / "visualize_eigen_linearity.py"
    spec = importlib.util.spec_from_file_location(
        "eigenvectors_linearity_composite_source", source_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load plotting source from {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_pair(path: Path) -> tuple[np.ndarray, np.ndarray]:
    pair = mpimg.imread(path)
    height, width = pair.shape[:2]
    if width < 2 * height:
        raise ValueError(f"Unexpected pair aspect ratio for {path}: {width}x{height}")
    return pair[:, :height], pair[:, width - height :]


def add_actual_ris_boundary(
    generated: np.ndarray,
    predicted: np.ndarray,
    alpha: float = 0.95,
    thickness: int = 3,
) -> np.ndarray:
    generated_values = 2.0 * generated[..., :3] - 1.0
    mask = np.all(np.abs(generated_values) > alpha, axis=2)
    interior = mask.copy()
    for _ in range(thickness):
        padded = np.pad(interior, 1, mode="edge")
        interior = (
            interior
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
    boundary = mask & ~interior
    outlined = predicted.copy()
    outlined[boundary, :3] = np.asarray([1.0, 0.84, 0.0])
    if outlined.shape[2] == 4:
        outlined[boundary, 3] = 1.0
    return outlined


def draw_image_grid(
    figure: plt.Figure,
    subplot_spec,
    images: list[np.ndarray],
    columns: int = 3,
    preserve_aspect: bool = True,
) -> list[plt.Axes]:
    if len(images) % columns != 0:
        raise ValueError(
            f"Image count {len(images)} is not divisible by {columns} columns"
        )
    rows = len(images) // columns
    grid = subplot_spec.subgridspec(
        rows, columns, wspace=0.020, hspace=0.020
    )
    axes: list[plt.Axes] = []
    for index, sample in enumerate(images):
        axis = figure.add_subplot(grid[index // columns, index % columns])
        axis.imshow(
            sample,
            interpolation="nearest",
            aspect="equal" if preserve_aspect else "auto",
        )
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(0.55)
        axes.append(axis)
    return axes


def compact_density_axis(
    axis: plt.Axes,
    show_ylabel: bool,
    title_size: float,
    title_pad: float,
    xlabel_size: float,
    xlabel_pad: float,
    legend_labels: tuple[str, str],
    legend_location: str,
    legend_fontsize: float,
) -> None:
    axis.set_title(axis.get_title(), fontsize=title_size, pad=title_pad)
    axis.xaxis.label.set_size(xlabel_size)
    axis.yaxis.label.set_size(5.0)
    axis.xaxis.labelpad = xlabel_pad
    axis.yaxis.labelpad = 0.2
    axis.tick_params(axis="both", labelsize=4.2, length=2.2, width=0.55, pad=0.8)
    for spine in axis.spines.values():
        spine.set_linewidth(0.55)
    if not show_ylabel:
        axis.set_ylabel("")
        axis.set_yticks([])
    legend = axis.get_legend()
    if legend is not None:
        handles, _ = axis.get_legend_handles_labels()
        legend.remove()
        if legend_location == "inside":
            axis.legend(
                handles,
                legend_labels,
                frameon=True,
                fontsize=legend_fontsize,
                handlelength=1.25,
                borderpad=0.22,
                labelspacing=0.22,
                loc="upper right",
            )


def draw_density_row(
    figure: plt.Figure,
    subplot_spec,
    z: np.ndarray,
    event: np.ndarray,
    title_size: float = 6.0,
    title_pad: float = 1.2,
    xlabel_size: float = 5.2,
    xlabel_pad: float = 1.0,
    legend_labels: tuple[str, str] = ("All samples", "Severe RIS"),
    legend_location: str = "inside",
    legend_fontsize: float = 4.3,
    xlabels: tuple[str, str] | None = None,
) -> list[plt.Axes]:
    grid = subplot_spec.subgridspec(1, 2, wspace=0.032)
    axes: list[plt.Axes] = []
    for index in range(2):
        axis = figure.add_subplot(grid[0, index])
        projection_source.draw_density_panel(
            axis,
            z[:, index],
            event,
            index + 1,
            show_legend=index == 0,
        )
        if xlabels is not None:
            axis.set_xlabel(xlabels[index])
        compact_density_axis(
            axis,
            show_ylabel=index == 0,
            title_size=title_size,
            title_pad=title_pad,
            xlabel_size=xlabel_size,
            xlabel_pad=xlabel_pad,
            legend_labels=legend_labels,
            legend_location=legend_location,
            legend_fontsize=legend_fontsize,
        )
        axes.append(axis)
    if legend_location == "above":
        handles, _ = axes[0].get_legend_handles_labels()
        axes[0].legend(
            handles,
            legend_labels,
            loc="lower center",
            bbox_to_anchor=(1.015, 1.10),
            ncol=2,
            frameon=False,
            fontsize=legend_fontsize,
            handlelength=1.5,
            columnspacing=1.2,
            borderaxespad=0.0,
        )
    axes[0].get_xticklabels()[-1].set_horizontalalignment("right")
    axes[1].get_xticklabels()[0].set_horizontalalignment("left")
    return axes


def draw_dual_axis_linearity(
    figure: plt.Figure,
    subplot_spec,
    summary_source: ModuleType,
    stacked: dict[str, np.ndarray],
    legend_location: str = "upper center",
    legend_fontsize: float = 4.2,
    curve_linewidth_scale: float = 1.0,
    show_odd_rank_markers: bool = False,
    show_all_rank_markers: bool = False,
    marker_size: float = 2.4,
    nrmse_legend_label: str = "paired NRMSE",
    r2_legend_label: str = r"$R^2$",
    max_rank: int | None = None,
    tick_rank_interval: int | None = None,
    x_tick_labelsize: float = 4.5,
    annotate_first_r2: bool = False,
    shared_y_scale: bool = False,
    show_closer_arrow: bool = False,
    use_log_mean_eigenvalue: bool = False,
) -> list[plt.Axes]:
    ranks = stacked["rank"]
    rank_mask = (
        np.ones(ranks.shape, dtype=bool)
        if max_rank is None
        else ranks <= max_rank
    )
    ranks = ranks[rank_mask]
    if use_log_mean_eigenvalue:
        mean_eigenvalues = np.mean(stacked["lambda"][:, rank_mask], axis=0)
        if not np.all(np.isfinite(mean_eigenvalues)) or not np.all(
            mean_eigenvalues > 0.0
        ):
            raise ValueError("Mean class eigenvalues must be finite and positive")
        x_values = np.log(mean_eigenvalues)
    else:
        x_values = ranks
    nrmse_axis = figure.add_subplot(subplot_spec)
    r2_axis = nrmse_axis.twinx()

    summary_source.band_plot(
        nrmse_axis,
        x_values,
        stacked["nrmse"][:, rank_mask],
        summary_source.CLR_PRED,
        nrmse_legend_label,
    )
    summary_source.band_plot(
        r2_axis,
        x_values,
        stacked["r2_q"][:, rank_mask],
        summary_source.CLR_GEN,
        r2_legend_label,
    )
    for axis in (nrmse_axis, r2_axis):
        for line in axis.lines:
            line.set_linewidth(line.get_linewidth() * curve_linewidth_scale)
            if show_odd_rank_markers or show_all_rank_markers:
                marker_indices = (
                    np.arange(ranks.size)
                    if show_all_rank_markers
                    else np.flatnonzero(ranks % 2 == 1)
                )
                line.set_marker("o")
                line.set_markevery(marker_indices.tolist())
                line.set_markersize(marker_size)
                line.set_markerfacecolor("white")
                line.set_markeredgecolor(line.get_color())
                line.set_markeredgewidth(0.65)

    if use_log_mean_eigenvalue:
        nrmse_axis.set_xlabel(r"$\log \lambda_i$", fontsize=5.3, labelpad=1.0)
    else:
        if tick_rank_interval is None:
            tick_ranks = np.asarray([1, 10, 20, 30, 40, 50])
        else:
            tick_ranks = np.unique(
                np.concatenate(
                    (
                        np.asarray([1]),
                        np.arange(
                            tick_rank_interval,
                            ranks[-1] + 1,
                            tick_rank_interval,
                        ),
                    )
                )
            )
        tick_ranks = tick_ranks[tick_ranks <= ranks[-1]]
        nrmse_axis.set_xticks(
            tick_ranks, [f"$u_{{{rank}}}$" for rank in tick_ranks]
        )
        nrmse_axis.set_xlabel(
            "Class covariance eigenvector", fontsize=5.3, labelpad=1.0
        )
    if max_rank is not None:
        nrmse_axis.margins(x=0.05)
    nrmse_axis.set_ylabel("NRMSE", color=summary_source.CLR_PRED, fontsize=5.0, labelpad=0.2)
    r2_axis.set_ylabel(r"$R^2$", color=summary_source.CLR_GEN, fontsize=5.3, labelpad=0.6)
    if shared_y_scale:
        nrmse_axis.set_ylim(0.14, 1.02)
        r2_axis.set_ylim(0.14, 1.02)
        for axis in (nrmse_axis, r2_axis):
            axis.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    else:
        nrmse_axis.set_ylim(0.14, 0.85)
        r2_axis.set_ylim(0.0, 1.02)
    if annotate_first_r2:
        first_r2 = float(np.nanmean(stacked["r2_q"][:, rank_mask], axis=0)[0])
        r2_axis.annotate(
            r"$R_1^2 \approx 0.97$",
            xy=(x_values[0], first_r2),
            xytext=(4.0, -4.0),
            textcoords="offset points",
            color=summary_source.CLR_GEN,
            fontsize=4.2,
            ha="left",
            va="top",
        )
    nrmse_axis.set_axisbelow(True)
    nrmse_axis.grid(
        True,
        which="major",
        color="#d9d9d9",
        linewidth=0.45,
        alpha=0.65,
    )
    if show_closer_arrow:
        for label, color, start_y, end_y in (
            ("more linear", summary_source.CLR_GEN, 0.61, 0.83),
            ("close to linear prediction", summary_source.CLR_PRED, 0.50, 0.28),
        ):
            nrmse_axis.annotate(
                "", xy=(0.93, end_y), xytext=(0.93, start_y),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops={"arrowstyle": "-|>", "color": color,
                            "linewidth": 0.75, "mutation_scale": 6.0},
            )
            nrmse_axis.text(
                0.90, (start_y + end_y) / 2, label,
                transform=nrmse_axis.transAxes, color=color,
                fontsize=4.8, fontweight="bold", ha="right", va="center",
            )

    nrmse_axis.tick_params(
        axis="x", labelsize=x_tick_labelsize, length=2.4, width=0.55, pad=1.3
    )
    nrmse_axis.tick_params(
        axis="y",
        labelsize=4.5,
        length=2.4,
        width=0.55,
        pad=1.3,
        colors=summary_source.CLR_PRED,
    )
    r2_axis.tick_params(
        axis="y",
        labelsize=4.5,
        length=2.4,
        width=0.55,
        pad=1.3,
        colors=summary_source.CLR_GEN,
    )
    nrmse_axis.spines["left"].set_color(summary_source.CLR_PRED)
    r2_axis.spines["right"].set_color(summary_source.CLR_GEN)
    for axis in (nrmse_axis, r2_axis):
        for spine in axis.spines.values():
            spine.set_linewidth(0.55)

    handles_left, labels_left = nrmse_axis.get_legend_handles_labels()
    handles_right, labels_right = r2_axis.get_legend_handles_labels()
    nrmse_axis.legend(
        handles_left + handles_right,
        labels_left + labels_right,
        loc=legend_location,
        bbox_to_anchor=(0.5, 0.03) if legend_location == "lower center" else None,
        ncol=2,
        frameon=True,
        fontsize=legend_fontsize,
        handlelength=1.5,
        columnspacing=0.9,
        borderpad=0.25,
    )
    return [nrmse_axis, r2_axis]


def fit_vertical_extent(
    figure: plt.Figure,
    plot_axes: list[plt.Axes],
    image_axes: list[plt.Axes],
) -> None:
    for _ in range(2):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()

        target_bottom = min(axis.get_position().y0 for axis in image_axes)
        target_top = max(axis.get_position().y1 for axis in image_axes)
        frame_bottom = min(axis.get_position().y0 for axis in plot_axes)
        frame_top = max(axis.get_position().y1 for axis in plot_axes)

        tight_boxes = [
            axis.get_tightbbox(renderer).transformed(
                figure.transFigure.inverted()
            )
            for axis in plot_axes
        ]
        tight_bottom = min(bounds.y0 for bounds in tight_boxes)
        tight_top = max(bounds.y1 for bounds in tight_boxes)
        bottom_extension = frame_bottom - tight_bottom
        top_extension = tight_top - frame_top

        fitted_bottom = target_bottom + bottom_extension
        fitted_top = target_top - top_extension
        fitted_height = fitted_top - fitted_bottom
        frame_height = frame_top - frame_bottom
        if fitted_height <= 0.0 or frame_height <= 0.0:
            raise ValueError("Unable to fit plot labels within the image-grid height")

        updates: list[tuple[plt.Axes, list[float]]] = []
        seen_positions: set[tuple[float, float, float, float]] = set()
        for axis in plot_axes:
            position = axis.get_position()
            position_key = tuple(round(value, 12) for value in position.bounds)
            if position_key in seen_positions:
                continue
            seen_positions.add(position_key)
            relative_bottom = (position.y0 - frame_bottom) / frame_height
            relative_height = position.height / frame_height
            updates.append(
                (
                    axis,
                    [
                    position.x0,
                    fitted_bottom + relative_bottom * fitted_height,
                    position.width,
                    relative_height * fitted_height,
                    ],
                )
            )
        for axis, position in updates:
            axis.set_position(position)


def add_panel_label(
    figure: plt.Figure,
    subplot_spec,
    label: str,
    y_offset: float,
) -> None:
    bounds = subplot_spec.get_position(figure)
    figure.text(
        0.5 * (bounds.x0 + bounds.x1),
        bounds.y0 - y_offset,
        label,
        ha="center",
        va="top",
        fontsize=5.8,
    )


def shrink_axes_from_top(plot_axes: list[plt.Axes], fraction: float) -> None:
    if not 0.0 <= fraction < 1.0:
        raise ValueError("Top-shrink fraction must be in [0, 1)")
    if fraction == 0.0:
        return
    position = plot_axes[0].get_position()
    fitted_position = [
        position.x0,
        position.y0,
        position.width,
        position.height * (1.0 - fraction),
    ]
    for axis in plot_axes:
        axis.set_position(fitted_position)


def scale_panel_heights(figure, image_rows, plot_rows, scale):
    """Compact panel heights while preserving physical gaps and text sizes."""
    old_height = figure.get_figheight()
    positions = {axis: axis.get_position().frozen() for axis in figure.axes}
    row_levels = [sorted({positions[a].y0 for a in row}) for row in image_rows]
    row_losses = [
        sum(next(positions[a].height for a in row if positions[a].y0 == level)
            for level in levels) * (1 - scale)
        for row, levels in zip(image_rows, row_levels)
    ]
    remaining = 1 - sum(row_losses)
    row_shifts = [-row_losses[1], 0.0]
    updates = {}
    legend_updates = []
    for row_index, (images, plots) in enumerate(zip(image_rows, plot_rows)):
        shift = row_shifts[row_index]
        for axis in images:
            p = positions[axis]
            below_loss = sum(
                next(positions[a].height for a in images if positions[a].y0 == level)
                for level in row_levels[row_index] if level < p.y0
            ) * (1 - scale)
            updates[axis] = (p.x0, (p.y0 + shift - below_loss) / remaining,
                             p.width, p.height * scale / remaining)
        for axis in plots:
            p = positions[axis]
            bounds = (p.x0, (p.y0 + shift) / remaining,
                      p.width, p.height * scale / remaining)
            # Include the overlaid right axis in each plot's resize.
            for candidate, candidate_position in positions.items():
                if np.allclose(candidate_position.bounds, p.bounds, atol=1e-12):
                    updates[candidate] = bounds
            legend = axis.get_legend()
            if legend is not None:
                anchor = legend.get_bbox_to_anchor().transformed(
                    figure.transFigure.inverted())
                if anchor.y0 > p.y1:
                    legend_updates.append((legend, anchor.x0,
                        (anchor.y0 + shift - p.height * (1 - scale)) / remaining))
    for label in figure.texts:
        x, y = label.get_position()
        shift = row_shifts[0] if label.get_text().startswith(("(a)", "(b)")) else 0.0
        label.set_position((x, (y + shift) / remaining))
    figure.set_size_inches(figure.get_figwidth(), old_height * remaining)
    for axis, bounds in updates.items():
        axis.set_position(bounds)
    for legend, x, y in legend_updates:
        legend.set_bbox_to_anchor((x, y), transform=figure.transFigure)


def expand_selected_panel_heights(figure, image_rows, linearity_axes,
                                  image_scale, linearity_scale):
    """Expand panel geometry in physical units while retaining font sizes."""
    old_height = figure.get_figheight()
    positions = {axis: axis.get_position().frozen() for axis in figure.axes}
    bottoms = [min(positions[a].y0 for a in row) for row in image_rows]
    spans = [max(positions[a].y1 for a in row) - bottom
             for row, bottom in zip(image_rows, bottoms)]
    additions = [span * (image_scale - 1) for span in spans]
    ratio = 1 + sum(additions)
    top_axes = set(image_rows[0]) | set(linearity_axes)
    legend_anchors = []
    for axis in figure.axes:
        legend = axis.get_legend()
        if legend is not None and axis not in linearity_axes:
            anchor = legend.get_bbox_to_anchor().transformed(
                figure.transFigure.inverted())
            legend_anchors.append((legend, anchor.x0, anchor.y0 / ratio))
    figure.set_size_inches(figure.get_figwidth(), old_height * ratio)
    for axis, p in positions.items():
        y, height = p.y0, p.height
        for row, bottom in zip(image_rows, bottoms):
            if axis in row:
                y = bottom + (y - bottom) * image_scale
                height *= image_scale
        if axis in linearity_axes:
            height *= linearity_scale
        if axis in top_axes:
            y += additions[1]
        axis.set_position((p.x0, y / ratio, p.width, height / ratio))
    for label in figure.texts:
        x, y = label.get_position()
        if label.get_text().startswith(("(a)", "(b)")):
            y += additions[1]
        label.set_position((x, y / ratio))
    for legend, x, y in legend_anchors:
        legend.set_bbox_to_anchor((x, y), transform=figure.transFigure)


def generate(
    sample_files: tuple[str, ...] = SAMPLE_FILES,
    output_stem: Path = OUTPUT_STEM,
    figure_height: float = FIGURE_HEIGHT_IN,
    width_ratios: tuple[float, float] = (0.550, 0.450),
    image_columns: int = 3,
    preserve_image_aspect: bool = True,
    column_wspace: float = 0.100,
    row_hspace: float = 0.190,
    density_title_size: float = 6.0,
    density_title_pad: float = 1.2,
    density_xlabel_size: float = 5.2,
    density_xlabel_pad: float = 1.0,
    density_legend_labels: tuple[str, str] = ("All samples", "Severe RIS"),
    density_legend_location: str = "inside",
    density_legend_fontsize: float = 4.3,
    density_xlabels: tuple[str, str] | None = None,
    linearity_legend_location: str = "upper center",
    linearity_legend_fontsize: float = 4.2,
    linearity_curve_linewidth_scale: float = 1.0,
    linearity_show_odd_rank_markers: bool = False,
    linearity_show_all_rank_markers: bool = False,
    linearity_marker_size: float = 2.4,
    linearity_nrmse_legend_label: str = "paired NRMSE",
    linearity_r2_legend_label: str = r"$R^2$",
    linearity_max_rank: int | None = None,
    linearity_tick_rank_interval: int | None = None,
    linearity_x_tick_labelsize: float = 4.5,
    linearity_annotate_first_r2: bool = False,
    linearity_shared_y_scale: bool = False,
    linearity_show_closer_arrow: bool = False,
    linearity_use_log_mean_eigenvalue: bool = False,
    linearity_top_shrink_fraction: float = 0.0,
    panel_label_y_offset: float = 0.055,
    bottom_panel_label_y_offset: float | None = None,
    swap_right_panels: bool = False,
    outline_actual_ris: bool = False,
    predicted_panel_label: str = "(c) RIS regions predicted from initial noise",
    mean_coverage_panels: bool = False,
    panel_height_scale: float = 1.0,
    image_height_multiplier: float = 1.0,
    linearity_height_multiplier: float = 1.0,
) -> None:
    generated_images: list[np.ndarray] = []
    predicted_images: list[np.ndarray] = []
    for filename in sample_files:
        generated, predicted = split_pair((RIS_SAMPLE_DIR / filename) if (RIS_SAMPLE_DIR / filename).exists() else HERE.parent / "tmp" / filename)
        generated_images.append(generated)
        if outline_actual_ris:
            predicted = add_actual_ris_boundary(generated, predicted)
        predicted_images.append(predicted)

    z, event = projection_source.load_projection_data(EDM_ROOT)
    summary_source = load_summary_visualizer()
    _, stacked, _ = summary_source.load_all(
        EDM_ROOT / "eigenvectors_linearity" / "results"
    )

    with plt.rc_context(matplotlib.rcParamsDefault):
        matplotlib.rcParams["mathtext.fontset"] = "cm"
        figure = plt.figure(
            figsize=(ICLR_TEXT_WIDTH_IN, figure_height),
            dpi=OUTPUT_DPI,
            facecolor="white",
        )
        outer = figure.add_gridspec(
            2,
            2,
            width_ratios=width_ratios,
            height_ratios=(1.0, 1.0),
            left=0.015,
            right=0.950,
            bottom=0.100,
            top=0.990,
            wspace=column_wspace,
            hspace=row_hspace,
        )

        generated_axes = draw_image_grid(
            figure,
            outer[0, 0],
            generated_images,
            columns=image_columns,
            preserve_aspect=preserve_image_aspect,
        )
        predicted_axes = draw_image_grid(
            figure,
            outer[1, 0],
            predicted_images,
            columns=image_columns,
            preserve_aspect=preserve_image_aspect,
        )
        density_spec = outer[1, 1] if swap_right_panels else outer[0, 1]
        linearity_spec = outer[0, 1] if swap_right_panels else outer[1, 1]

        density_axes = draw_density_row(
            figure,
            density_spec,
            z,
            event,
            title_size=density_title_size,
            title_pad=density_title_pad,
            xlabel_size=density_xlabel_size,
            xlabel_pad=density_xlabel_pad,
            legend_labels=density_legend_labels,
            legend_location=density_legend_location,
            legend_fontsize=density_legend_fontsize,
            xlabels=density_xlabels,
        )
        linearity_axes = draw_dual_axis_linearity(
            figure,
            linearity_spec,
            summary_source,
            stacked,
            legend_location=linearity_legend_location,
            legend_fontsize=linearity_legend_fontsize,
            curve_linewidth_scale=linearity_curve_linewidth_scale,
            show_odd_rank_markers=linearity_show_odd_rank_markers,
            show_all_rank_markers=linearity_show_all_rank_markers,
            marker_size=linearity_marker_size,
            nrmse_legend_label=linearity_nrmse_legend_label,
            r2_legend_label=linearity_r2_legend_label,
            max_rank=linearity_max_rank,
            tick_rank_interval=linearity_tick_rank_interval,
            x_tick_labelsize=linearity_x_tick_labelsize,
            annotate_first_r2=linearity_annotate_first_r2,
            shared_y_scale=linearity_shared_y_scale,
            show_closer_arrow=linearity_show_closer_arrow,
            use_log_mean_eigenvalue=linearity_use_log_mean_eigenvalue,
        )

        density_reference_axes = predicted_axes if swap_right_panels else generated_axes
        linearity_reference_axes = generated_axes if swap_right_panels else predicted_axes
        fit_vertical_extent(figure, density_axes, density_reference_axes)
        fit_vertical_extent(figure, linearity_axes, linearity_reference_axes)
        shrink_axes_from_top(linearity_axes, linearity_top_shrink_fraction)

        right_top_label = (
            "(b) Linearity between initial and final projections across eigenvectors"
            if swap_right_panels
            else "(b) Initial noise projection density"
        )
        right_bottom_label = (
            "(d) Initial noise projection density"
            if swap_right_panels
            else "(d) Linearity between initial and final projections across eigenvectors"
        )

        add_panel_label(
            figure,
            outer[0, 0],
            "(a) Generated samples",
            panel_label_y_offset,
        )
        add_panel_label(
            figure,
            outer[1, 0],
            predicted_panel_label,
            (
                panel_label_y_offset
                if bottom_panel_label_y_offset is None
                else bottom_panel_label_y_offset
            ),
        )
        add_panel_label(
            figure,
            outer[0, 1],
            right_top_label,
            panel_label_y_offset,
        )
        add_panel_label(
            figure,
            outer[1, 1],
            right_bottom_label,
            (
                panel_label_y_offset
                if bottom_panel_label_y_offset is None
                else bottom_panel_label_y_offset
            ),
        )

        if mean_coverage_panels:
            from replace_density_with_mean_coverage import replace_panels
            image_gap = (
                generated_axes[1].get_position().x0
                - generated_axes[0].get_position().x1
            )
            replace_panels(density_axes, gap=image_gap)
            for axis in linearity_axes:
                axis.set_ylabel("")

        if panel_height_scale != 1.0:
            scale_panel_heights(
                figure, [generated_axes, predicted_axes],
                ([linearity_axes, density_axes] if swap_right_panels
                 else [density_axes, linearity_axes]), panel_height_scale,
            )

        if image_height_multiplier != 1.0 or linearity_height_multiplier != 1.0:
            expand_selected_panel_heights(
                figure, [generated_axes, predicted_axes], linearity_axes,
                image_height_multiplier, linearity_height_multiplier,
            )

        if linearity_use_log_mean_eigenvalue:
            linearity_axes[0].xaxis.label.set_fontsize(8.7)
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            xlabel_bottom = linearity_axes[0].xaxis.label.get_window_extent(renderer).y0
            for label in figure.texts:
                if label.get_text().startswith("(b) Linearity"):
                    overlap = label.get_window_extent(renderer).y1 + 8 - xlabel_bottom
                    if overlap > 0:
                        x, y = label.get_position()
                        label.set_position((x, y - overlap / figure.bbox.height))

        figure.savefig(
            output_stem.with_suffix(".png"),
            dpi=OUTPUT_DPI,
            facecolor="white",
            bbox_inches=None,
            pad_inches=0,
        )
        figure.savefig(
            output_stem.with_suffix(".pdf"),
            facecolor="white",
            bbox_inches=None,
            pad_inches=0,
        )
        if image_height_multiplier != 1.0 or linearity_height_multiplier != 1.0:
            from matplotlib.transforms import Bbox
            for label in figure.texts:
                label.set_visible(False)
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            for name, axes in (
                ("a_generated_samples", generated_axes),
                ("b_projection_linearity", linearity_axes),
                ("c_saturated_area", predicted_axes),
            ):
                bounds = Bbox.union([axis.get_tightbbox(renderer) for axis in axes])
                bounds = bounds.padded(10).transformed(figure.dpi_scale_trans.inverted())
                figure.savefig(output_stem.parent / f"{name}.png", dpi=OUTPUT_DPI,
                               facecolor="white", bbox_inches=bounds, pad_inches=0)
        plt.close(figure)

    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)
    print(f"[figure] {output_stem.with_suffix('.pdf')}", flush=True)


if __name__ == "__main__":
    generate()
