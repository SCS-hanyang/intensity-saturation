#!/bin/bash
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --gres=gpu:bk:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/workspace/z_max_sweep/evaluation_10k/logs/%A_%a.out
#SBATCH --error=/path/to/workspace/z_max_sweep/evaluation_10k/logs/%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /path/to/workspace/Linear_CFG/edm2
exec /path/to/workspace/.venv/bin/python -u /path/to/workspace/z_max_sweep/evaluate_10k.py "$1" --rank "${SLURM_ARRAY_TASK_ID:-0}"
