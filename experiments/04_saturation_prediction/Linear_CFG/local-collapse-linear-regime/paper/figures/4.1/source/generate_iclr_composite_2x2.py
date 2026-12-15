#!/usr/bin/env python3
"""Generate the 2x2-sample, 40:60 ICLR-width overview variant."""

from pathlib import Path

import generate_iclr_composite as source


HERE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.1/source/generate_iclr_composite_2x2.py').parent
OUTPUT_STEM = HERE.parent / "tmp" / "ris_projection_linearity_overview_2x2_40_60"
SAMPLE_FILES = (
    "15_class_000_seed_1164.png",
    source.SAMPLE_FILES[1],
    source.SAMPLE_FILES[2],
    source.SAMPLE_FILES[4],
)


def generate(
    output_stem: Path = OUTPUT_STEM,
    swap_right_panels: bool = False,
    use_log_mean_eigenvalue: bool = False,
    use_saturated_area_labels: bool = False,
    mean_coverage_panels: bool = False,
    panel_height_scale: float = 1.0,
    image_height_multiplier: float = 1.0,
    linearity_height_multiplier: float = 1.0,
) -> None:
    nrmse_legend_label = (
        "NRMSE"
        if swap_right_panels
        else r"$\mathrm{NRMSE}(\hat{a}_i,\,a_i)$"
    )
    r2_legend_label = "R²" if swap_right_panels else r"$R^2(\hat{a}_i,\,a_i)$"
    source.generate(
        panel_height_scale=panel_height_scale,
        image_height_multiplier=image_height_multiplier,
        linearity_height_multiplier=linearity_height_multiplier,
        mean_coverage_panels=mean_coverage_panels,
        sample_files=SAMPLE_FILES,
        output_stem=output_stem,
        figure_height=4.365,
        width_ratios=(0.400, 0.600),
        image_columns=2,
        preserve_image_aspect=False,
        column_wspace=0.120,
        row_hspace=0.120,
        density_title_size=6.6,
        density_title_pad=2.0,
        density_xlabel_size=5.8,
        density_xlabel_pad=1.8,
        density_legend_labels=(
            r"$p(z_i)$",
            (
                r"$p(z_i\mid \mathrm{Satu.\ Area}\geq 20\%)$"
                if use_saturated_area_labels
                else r"$p(z_i\mid \mathrm{RIS\ coverage}\geq 20\%)$"
            ),
        ),
        density_legend_location="above",
        density_legend_fontsize=5.2,
        density_xlabels=(r"$z_1$", r"$z_2$"),
        linearity_legend_location=(
            "upper left" if swap_right_panels else "lower center"
        ),
        linearity_legend_fontsize=5.2,
        linearity_curve_linewidth_scale=0.49,
        linearity_show_all_rank_markers=True,
        linearity_marker_size=1.92,
        linearity_nrmse_legend_label=nrmse_legend_label,
        linearity_r2_legend_label=r2_legend_label,
        linearity_max_rank=30,
        linearity_tick_rank_interval=6,
        linearity_x_tick_labelsize=5.0,
        linearity_annotate_first_r2=False,
        linearity_shared_y_scale=swap_right_panels,
        linearity_show_closer_arrow=swap_right_panels,
        linearity_use_log_mean_eigenvalue=use_log_mean_eigenvalue,
        linearity_top_shrink_fraction=0.05,
        panel_label_y_offset=0.010,
        bottom_panel_label_y_offset=0.018,
        swap_right_panels=swap_right_panels,
        outline_actual_ris=False,
        predicted_panel_label=(
            "(c) Saturated Area predicted from initial noise"
            if use_saturated_area_labels
            else "(c) RIS regions predicted from initial noise"
        ),
    )


if __name__ == "__main__":
    generate()
