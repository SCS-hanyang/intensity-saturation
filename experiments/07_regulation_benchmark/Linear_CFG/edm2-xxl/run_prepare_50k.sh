#!/bin/bash
# One-time: download the guided model pair, estimate stable top-5 unconditional
# statistics, and build the real ImageNet feature bank.
#SBATCH --job-name=prep_xxl
#SBATCH --account=ms
#SBATCH --output=output/%A_prep_res.txt
#SBATCH --error=output/%A_prep_err.txt
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:bk:1
#SBATCH -t 720:00:00

set -euo pipefail
cd /path/to/workspace/Linear_CFG/edm2-xxl
OUTROOT=/path/to/outputs/generated_50k_edm2-xxl
mkdir -p "${OUTROOT}/_reference"

uv run download_models.py
uv run compute_uncond_stats.py \
  --network pretrained/edm2-img512-xs-uncond-2147483-0.015.pkl \
  --out uncond_stats \
  --min_samples 4096 --max_samples 20000 --check_every 2048 \
  --microbatch 4 --stats_batch 32

uv run ../edm2/prepare_real_reference.py \
  --imagenet_root /path/to/datasets/imagenet/ILSVRC/Data/CLS-LOC/train \
  --num_classes 1000 --per_class 50 --resolution 512 \
  --out "${OUTROOT}/_reference/real_inception_50k.pt" \
  --batch 64 --workers 32
