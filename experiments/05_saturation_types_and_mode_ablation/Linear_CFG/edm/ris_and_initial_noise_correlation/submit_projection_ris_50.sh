#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
mkdir -p results/projection_ris/logs

compute_job="$(sbatch --parsable run_projection_ris_50.sbatch)"
plot_job="$(sbatch --parsable --dependency="afterok:${compute_job}" run_projection_ris_plot.sbatch)"

echo "projection compute array: ${compute_job}"
echo "projection figures: ${plot_job}"
