#!/bin/bash
# One array task per line of a job file. Usage:
#   sbatch -p node2 --array=0-11 run_eval.sbatch jobs_node2.txt
#   sbatch -p main  --array=0-4  run_eval.sbatch jobs_main.txt
#SBATCH --job-name=fddino_is
#SBATCH --account=ms
#SBATCH --output=/path/to/workspace/model_performance_IS_FD_DINO/logs/%A_%a.out
#SBATCH --error=/path/to/workspace/model_performance_IS_FD_DINO/logs/%A_%a.err
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH -t 24:00:00
set -euo pipefail
HERE=/path/to/workspace/model_performance_IS_FD_DINO
JOBFILE="$HERE/${1:?job file}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBFILE")
read -r SERVER ROOT METHOD <<< "$LINE"
DATASET=$(basename "$ROOT")
TAG="${SERVER}__${DATASET}__${METHOD}"
hostname; echo "$TAG"; nvidia-smi --query-gpu=name --format=csv,noheader
cd /path/to/workspace
unset VIRTUAL_ENV
uv run python "$HERE/evaluate_fd_dino_is.py" \
  --images "$ROOT/$METHOD" --tag "$TAG" --server "$SERVER" --dataset "$DATASET" --method "$METHOD" \
  --output-dir "$HERE" --batch 64 --workers 8
