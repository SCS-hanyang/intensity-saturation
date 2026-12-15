#!/bin/bash

#SBATCH --job-name=ris_noise
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --array=0-4
#SBATCH --output=results/logs/compute_%A_%a.out
#SBATCH --error=results/logs/compute_%A_%a.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/logs

uv run python analyze.py \
  --data-root /path/to/outputs/Covariance_ImageNetGenerated \
  --results-root "${SCRIPT_DIR}/results" \
  --num-shards 5 \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --top-ranks 1,2,3,4,5 \
  --lower-ranks 21,22,23,24,25 \
  --random-directions 5 \
  --alphas 0.90,0.95,0.975 \
  --max-samples 10000 \
  --batch-size 512 \
  --device cuda
