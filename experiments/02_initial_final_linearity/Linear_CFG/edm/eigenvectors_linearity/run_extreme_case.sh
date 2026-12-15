#!/bin/bash

#SBATCH --job-name=eiglin_extreme
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/extreme_%A.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/extreme_%A.err

# Determine whether actual extreme PCA coefficients are larger or smaller than
# their paired linear-Heun predictions.  CPU only; reads existing coeff dumps.

set -euo pipefail

SCRIPT_DIR=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity
cd "${SCRIPT_DIR}"

uv run python analyze_extreme_case.py \
  --results-root "${SCRIPT_DIR}/results" \
  "$@"
