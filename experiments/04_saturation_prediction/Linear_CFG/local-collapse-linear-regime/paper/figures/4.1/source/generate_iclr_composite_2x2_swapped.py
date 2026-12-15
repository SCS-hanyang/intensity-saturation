#!/usr/bin/env python3
"""Generate the Section 4.1 overview with the two right panels swapped."""

from pathlib import Path

import generate_iclr_composite_2x2 as variant


HERE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.1/source/generate_iclr_composite_2x2_swapped.py').parent
OUTPUT_STEM = HERE.parent / "ris_projection_linearity_overview_2x2_40_60_swapped_right"


if __name__ == "__main__":
    variant.generate(
        output_stem=OUTPUT_STEM,
        swap_right_panels=True,
        use_log_mean_eigenvalue=True,
        use_saturated_area_labels=True,
        mean_coverage_panels=True,
        panel_height_scale=0.9,
        image_height_multiplier=1.078,
        linearity_height_multiplier=1.05,
    )
