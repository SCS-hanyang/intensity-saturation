#!/bin/bash
#SBATCH --job-name=eq_accuracy_smoke
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/smoke_%j.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/smoke_%j.err

set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/equation_accuracy
PYTHON=/path/to/workspace/.venv/bin/python3
OUT="$ROOT/results_smoke"

"$PYTHON" "$ROOT/selftest.py"
"$PYTHON" "$ROOT/analyze.py" \
  --results-root "$OUT" \
  --classes 7 \
  --weights 1 2 \
  --basis-limit 128 \
  --max-samples 400 \
  --batch-size 100 \
  --operator-block 64 \
  --device cuda \
  --overwrite
"$PYTHON" "$ROOT/aggregate.py" \
  --results-root "$OUT" \
  --classes 7 \
  --bootstrap-reps 200 \
  --allow-partial
"$PYTHON" "$ROOT/plot.py" --results-root "$OUT"

