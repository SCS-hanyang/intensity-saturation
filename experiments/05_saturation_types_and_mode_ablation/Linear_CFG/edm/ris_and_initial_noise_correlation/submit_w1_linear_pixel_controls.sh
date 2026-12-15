#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
mkdir -p results/w1_linear_pixel_controls/logs

compute_job="$(sbatch --parsable run_w1_linear_pixel_controls_compute.sbatch)"
plot_job="$(sbatch --parsable --dependency="afterok:${compute_job}" run_w1_linear_pixel_controls_plot.sbatch)"

echo "w=1 all-pixel control compute array: ${compute_job}"
echo "dependent aggregation/plots: ${plot_job}"
