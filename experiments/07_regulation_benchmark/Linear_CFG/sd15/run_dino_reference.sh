#!/usr/bin/env bash
# DINOv2 COCO val2017 reference at 512 (COCO only exists on the main server).
#SBATCH --job-name=sd15-dinoref
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd15/output/%j_dinoref.txt
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 01:00:00
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/edm2" XFORMERS_DISABLED=1  # .venv xformers is built for torch 2.10
/path/to/workspace/.venv/bin/python -m sd15.prepare_dino_reference \
  --out sd15/_reference/coco2017_val_dinov2_512.pt
