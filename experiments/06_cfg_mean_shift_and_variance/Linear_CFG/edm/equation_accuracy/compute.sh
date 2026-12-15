#!/bin/bash
#SBATCH --job-name=eq_accuracy_compute
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --array=0-8%9
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/compute_%A_%a.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/compute_%A_%a.err

set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/equation_accuracy
PYTHON=/path/to/workspace/.venv/bin/python3

"$PYTHON" "$ROOT/analyze.py" \
  --results-root "$ROOT/results" \
  --device cuda \
  --batch-size 256 \
  --operator-block 256 \
  --num-shards 9 \
  --shard-id "$SLURM_ARRAY_TASK_ID"

