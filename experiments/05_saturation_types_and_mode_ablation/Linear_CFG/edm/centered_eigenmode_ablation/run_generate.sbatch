#!/usr/bin/env bash
#SBATCH --job-name=centered-u-remove
#SBATCH --partition=main
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/logs/generate_%A_%a.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/logs/generate_%A_%a.err

set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation
PYTHON=/path/to/workspace/.venv/bin/python3

cd /path/to/workspace/Linear_CFG/edm
export XFORMERS_DISABLED=1

"$PYTHON" "$ROOT/generate.py" \
  --class-position "$SLURM_ARRAY_TASK_ID" \
  --batch-size 128
