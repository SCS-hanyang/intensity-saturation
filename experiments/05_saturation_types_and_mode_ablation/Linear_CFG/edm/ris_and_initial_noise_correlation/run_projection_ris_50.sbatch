#!/bin/bash

#SBATCH --job-name=ris_proj50
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --array=0-4
#SBATCH --output=results/projection_ris/logs/compute_%A_%a.out
#SBATCH --error=results/projection_ris/logs/compute_%A_%a.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/projection_ris/logs

uv run python analyze.py \
  --data-root /path/to/outputs/Covariance_ImageNetGenerated \
  --results-root "${SCRIPT_DIR}/results/projection_ris" \
  --num-shards 5 \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --top-ranks 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50 \
  --lower-ranks 21,22,23,24,25 \
  --random-directions 5 \
  --alphas 0.90,0.95,0.975 \
  --max-samples 10000 \
  --batch-size 512 \
  --device cuda
