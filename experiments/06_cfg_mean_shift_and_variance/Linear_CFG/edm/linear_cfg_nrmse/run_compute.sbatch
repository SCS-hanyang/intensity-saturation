#!/bin/bash

#SBATCH --job-name=cfg_pc_nrmse
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --array=0-4
#SBATCH --output=results/logs/compute_%A_%a.out
#SBATCH --error=results/logs/compute_%A_%a.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/logs

/path/to/workspace/.venv/bin/python compute.py \
  --data-root /path/to/outputs/Covariance_ImageNetGenerated \
  --results-root "${SCRIPT_DIR}/results" \
  --weights 2,2.5,3,3.5,5 \
  --num-components 100 \
  --num-shards 5 \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --batch-size 128 \
  --ode-integration-steps 2048 \
  --device cuda
