#!/bin/bash

#SBATCH --job-name=w1_pix_ctrl
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --array=0-4
#SBATCH --output=results/w1_linear_pixel_controls/logs/compute_%A_%a.out
#SBATCH --error=results/w1_linear_pixel_controls/logs/compute_%A_%a.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/w1_linear_pixel_controls/logs

uv run python compute_w1_linear_pixel_controls.py \
  --data-root /path/to/outputs/Covariance_ImageNetGenerated \
  --output-root "${SCRIPT_DIR}/results/w1_linear_pixel_controls" \
  --num-shards 5 \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --batch-size 128 \
  --bins 512 \
  --histogram-limit 4 \
  --seed-shift 1 \
  --device cuda
