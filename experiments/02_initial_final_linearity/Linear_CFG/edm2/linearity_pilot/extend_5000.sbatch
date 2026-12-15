#!/bin/bash
#SBATCH --job-name=edm2-linearity-add3k
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --array=0-2%3
#SBATCH --gres=gpu:bk:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm2/linearity_pilot/%A_%a.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm2/linearity_pilot/%A_%a.err
set -euo pipefail
cd /path/to/workspace/Linear_CFG/edm2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
/path/to/workspace/.venv/bin/python -u linearity_pilot/extend_5000.py --shard "$SLURM_ARRAY_TASK_ID"
