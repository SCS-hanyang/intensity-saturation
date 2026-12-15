#!/bin/bash
# One-time: persist the full DiT model locally, estimate null-class top-5
# statistics with convergence checks, and cache real ImageNet features.
#SBATCH --job-name=prep_dit
#SBATCH --account=ms
#SBATCH --output=output/%A_prep_res.txt
#SBATCH --error=output/%A_prep_err.txt
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:bk:1
#SBATCH -t 720:00:00

set -euo pipefail
cd /path/to/workspace/Linear_CFG/dit-xl2
OUTROOT=/path/to/outputs/generated_50k_dit-xl2
mkdir -p "${OUTROOT}/_reference"

uv run download_model.py
uv run compute_uncond_stats.py \
  --model pretrained/DiT-XL-2-512 --out uncond_stats \
  --num_steps 250 --min_samples 4096 --max_samples 20000 \
  --check_every 2048 --microbatch 4 --stats_batch 32

uv run ../edm2/prepare_real_reference.py \
  --imagenet_root /path/to/datasets/imagenet/ILSVRC/Data/CLS-LOC/train \
  --num_classes 1000 --per_class 50 --resolution 512 \
  --out "${OUTROOT}/_reference/real_inception_50k.pt" \
  --batch 64 --workers 32
