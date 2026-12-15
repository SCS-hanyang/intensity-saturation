#!/bin/bash
#SBATCH --job-name=real-moments-w1
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --gres=gpu:bk:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-49%2
#SBATCH --output=/path/to/workspace/real_imagenet_statistics/logs/class_%A_%a.log
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1
cd /path/to/workspace/real_imagenet_statistics
exec /path/to/workspace/.venv/bin/python code/run_class.py --batch-size 256
