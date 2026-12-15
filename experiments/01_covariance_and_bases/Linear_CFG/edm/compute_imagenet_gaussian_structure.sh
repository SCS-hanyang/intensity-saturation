#!/bin/bash

#SBATCH --job-name=imagenet_cov
#SBATCH --account=ms
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/output/%A_imagenet_cov_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/output/%A_imagenet_cov_err.txt
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH -t 720:00:00

set -euo pipefail

echo "host: $(hostname)"
echo "job id: ${SLURM_JOB_ID:-local}"
echo "started: $(date --iso-8601=seconds)"
nvidia-smi

cd /path/to/workspace/Linear_CFG/edm

uv run compute_imagenet_gaussian_structure.py \
  --data-root /path/to/datasets/imagenet \
  --output-dir /path/to/outputs/imagenet_gaussian_structure \
  --classes 504 217 947 817 \
  --resolution 64 \
  --batch-size 256 \
  --num-workers 8 \
  --device cuda \
  --skip-uncondition \
  --accumulation-dtype float64 \
  --save-dtype float64

echo "finished: $(date --iso-8601=seconds)"
