#!/bin/bash

#SBATCH --job-name=cfg_ris_pred
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --array=0-4
#SBATCH --output=results/cfg_ris_mask_prediction/logs/compute_%A_%a.out
#SBATCH --error=results/cfg_ris_mask_prediction/logs/compute_%A_%a.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/cfg_ris_mask_prediction/logs

uv run python selftest_cfg_ris_masks.py
uv run python predict_cfg_ris_masks.py \
  --data-root /path/to/outputs/Covariance_ImageNetGenerated \
  --results-root "${SCRIPT_DIR}/results/cfg_ris_mask_prediction" \
  --num-shards 5 \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --batch-size 128 \
  --operator-block 128 \
  --ode-integration-steps 2048 \
  --ris-thresholds 0.90,0.95,1.00 \
  --device cuda \
  --overwrite
