#!/bin/bash
#SBATCH --job-name=eq_effect_compute
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --array=0-8%9
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/effect_compute_%A_%a.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/effect_compute_%A_%a.err

set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/equation_accuracy
PYTHON=/path/to/workspace/.venv/bin/python3

"$PYTHON" "$ROOT/effect_analyze.py" \
  --base-results-root "$ROOT/results" \
  --output-root "$ROOT/results/effect_size_analysis" \
  --device cuda \
  --batch-size 200 \
  --seed-block-size 100 \
  --num-shards 9 \
  --shard-id "$SLURM_ARRAY_TASK_ID"
