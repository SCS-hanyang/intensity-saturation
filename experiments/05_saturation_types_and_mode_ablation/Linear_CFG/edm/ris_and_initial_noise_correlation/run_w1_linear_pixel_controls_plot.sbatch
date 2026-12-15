#!/bin/bash

#SBATCH --job-name=w1_ctrl_plot
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=results/w1_linear_pixel_controls/logs/plot_%j.out
#SBATCH --error=results/w1_linear_pixel_controls/logs/plot_%j.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/w1_linear_pixel_controls/logs

uv run python plot_w1_linear_pixel_controls.py \
  --results-root "${SCRIPT_DIR}/results/w1_linear_pixel_controls" \
  --figures-root "${SCRIPT_DIR}/results/figures" \
  --expected-classes 57
