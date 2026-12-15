#!/bin/bash

#SBATCH --job-name=ris_mask_pred
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --array=0-4
#SBATCH --output=results/ris_mask_prediction/logs/compute_%A_%a.out
#SBATCH --error=results/ris_mask_prediction/logs/compute_%A_%a.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/ris_mask_prediction/logs

uv run python selftest_ris_masks.py
uv run python predict_ris_masks.py \
  --data-root /path/to/outputs/Covariance_ImageNetGenerated \
  --results-root "${SCRIPT_DIR}/results/ris_mask_prediction" \
  --num-shards 5 \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --batch-size 128 \
  --ris-thresholds 0.90,0.95,1.00 \
  --regression-folds 5 \
  --device cuda \
  --overwrite
