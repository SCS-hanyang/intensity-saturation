#!/bin/bash
#SBATCH --job-name=eq_effect_smoke
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/effect_smoke_%j.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/effect_smoke_%j.err

set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/equation_accuracy
PYTHON=/path/to/workspace/.venv/bin/python3

"$PYTHON" "$ROOT/effect_selftest.py"
"$PYTHON" "$ROOT/effect_analyze.py" \
  --base-results-root "$ROOT/results" \
  --output-root "$ROOT/results/effect_size_smoke" \
  --classes 7 \
  --weights 1 2 \
  --device cuda \
  --batch-size 200 \
  --seed-block-size 100 \
  --basis-limit 128 \
  --max-samples 1000 \
  --overwrite
