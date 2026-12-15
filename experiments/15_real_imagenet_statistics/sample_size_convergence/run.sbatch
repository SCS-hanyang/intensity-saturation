#!/bin/bash
#SBATCH --job-name=pca-sample-size
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --array=0-49%2
#SBATCH --output=/path/to/workspace/real_imagenet_statistics/sample_size_convergence/logs/class_%A_%a.log
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
cd /path/to/workspace/real_imagenet_statistics/sample_size_convergence
exec /path/to/workspace/.venv/bin/python code/run.py
