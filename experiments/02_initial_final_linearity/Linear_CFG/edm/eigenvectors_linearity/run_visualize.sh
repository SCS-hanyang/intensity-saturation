#!/bin/bash

#SBATCH --job-name=eiglin_viz
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 2:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/visualize_%A.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/visualize_%A.err

# Aggregate every per-class result into tables and figures.  Run after the
# whole run_analyze.sh array has finished.  CPU only.

set -euo pipefail

SCRIPT_DIR=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity
cd "${SCRIPT_DIR}"

uv run python visualize_eigen_linearity.py \
  --results-root "${SCRIPT_DIR}/results" \
  "$@"
