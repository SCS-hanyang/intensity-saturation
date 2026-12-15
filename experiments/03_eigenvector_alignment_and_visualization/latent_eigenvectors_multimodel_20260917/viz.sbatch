#!/bin/bash
#SBATCH --partition=main
#SBATCH --account=ms
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=00:30:00
#SBATCH --job-name=viz
#SBATCH --output=/path/to/workspace/latent_eigenvectors_multimodel_20260917/logs/viz_%j.log
set -euo pipefail
export HF_HOME=/path/to/datasets/huggingface HF_HUB_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID
cd /path/to/workspace/latent_eigenvectors_multimodel_20260917
/path/to/workspace/.venv/bin/python visualize.py --model "$@"
