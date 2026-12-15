#!/bin/bash
#SBATCH --partition=main
#SBATCH --account=ms
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=01:00:00
#SBATCH --job-name=pc1base
#SBATCH --output=/path/to/workspace/latent_eigenvectors_multimodel_20260917/logs/pc1base_%j.log
set -euo pipefail
export HF_HOME=/path/to/datasets/huggingface HF_HUB_OFFLINE=1
cd /path/to/workspace/latent_eigenvectors_multimodel_20260917
/path/to/workspace/.venv/bin/python sd2base_pc1_baseline.py
