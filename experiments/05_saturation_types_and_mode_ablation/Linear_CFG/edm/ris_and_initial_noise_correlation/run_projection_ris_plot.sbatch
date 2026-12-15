#!/bin/bash

#SBATCH --job-name=ris_proj_plot
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=results/projection_ris/logs/plot_%A.out
#SBATCH --error=results/projection_ris/logs/plot_%A.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/projection_ris/logs

uv run python plot_projection_ris.py \
  --results-root "${SCRIPT_DIR}/results/projection_ris" \
  --figures-root "${SCRIPT_DIR}/results/figures/projection_ris" \
  --expected-max-rank 50 \
  --group-size 5 \
  --bootstrap 500
