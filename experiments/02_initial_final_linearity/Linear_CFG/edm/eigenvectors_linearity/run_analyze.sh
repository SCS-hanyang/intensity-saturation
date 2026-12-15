#!/bin/bash

#SBATCH --job-name=eiglin
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH -t 4:00:00
#SBATCH --array=0-4
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/analyze_%A_%a.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/results/logs/analyze_%A_%a.err

# Per-class computation, sharded over the class list across the GPUs on
# node1.  Each shard reads a 1.2 GB covariance file and a 245 MB sample file per
# class and then does about 25 GFLOP of projection, so the wall time is set by
# I/O rather than by compute: roughly 3 s per class.

set -euo pipefail

SCRIPT_DIR=/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity
cd "${SCRIPT_DIR}"

uv run python analyze_eigen_linearity.py \
  --num-shards 5 \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --top-k 50 \
  --max-samples 10000 \
  --batch-size 1024 \
  --results-root "${SCRIPT_DIR}/results" \
  --device cuda \
  "$@"
