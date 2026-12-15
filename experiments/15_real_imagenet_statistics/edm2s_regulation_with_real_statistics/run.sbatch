#!/bin/bash
#SBATCH --job-name=real-edm2s-50k
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --nodelist=gpu-node
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --array=0-2%3
#SBATCH --time=18:00:00
#SBATCH --output=/path/to/workspace/real_imagenet_statistics/edm2s_real_statistics_50k/logs/worker_%A_%a.log
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export MPLCONFIGDIR=/tmp/real_edm2s_mpl
cd /path/to/workspace/real_imagenet_statistics/edm2s_real_statistics_50k
exec /path/to/workspace/.venv/bin/python code/pool_worker.py
