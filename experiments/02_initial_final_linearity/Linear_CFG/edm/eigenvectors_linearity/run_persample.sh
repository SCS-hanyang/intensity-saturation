#!/bin/bash

#SBATCH --job-name=eiglin_ps
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/persample_%A.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/persample_%A.err

# Per-sample agreement, read from the coefficient dumps run_analyze.sh wrote.
# Needs no covariance file and no GPU.

set -euo pipefail

SCRIPT_DIR=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity
cd "${SCRIPT_DIR}"

uv run python analyze_persample.py \
  --results-root "${SCRIPT_DIR}/results" \
  "$@"
