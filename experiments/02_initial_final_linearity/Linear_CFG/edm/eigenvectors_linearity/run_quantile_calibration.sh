#!/bin/bash

#SBATCH --job-name=eiglin_quantile
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/quantile_%A.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/quantile_%A.err

# Top-10 calibration and error size across actual-magnitude percentile bins.

set -euo pipefail

SCRIPT_DIR=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity
cd "${SCRIPT_DIR}"

uv run python analyze_quantile_calibration.py \
  --results-root "${SCRIPT_DIR}/results" \
  --top-k 10 \
  "$@"
