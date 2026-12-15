#!/bin/bash

#SBATCH --job-name=eiglin_verify
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH -t 2:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/verify_%A.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/verify_%A.err

# Reproduce a handful of samples from their seeds with the real conditional EDM
# model and compare against the stored final.npy.  Everything else in this
# folder assumes the recovered initial noise is the noise that produced the
# stored samples, so run this first and read results/verify_seeds.json.

set -euo pipefail

SCRIPT_DIR=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity
cd "${SCRIPT_DIR}"

uv run python analyze_eigen_linearity.py \
  --verify-seeds \
  --verify-class 0 \
  --verify-count 8 \
  --results-root "${SCRIPT_DIR}/results" \
  --device cuda \
  "$@"
