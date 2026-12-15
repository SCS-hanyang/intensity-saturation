#!/usr/bin/env bash
#SBATCH --job-name=centered-u-smoke
#SBATCH --partition=main
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/logs/smoke_%j.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/logs/smoke_%j.err

set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation
PYTHON=/path/to/workspace/.venv/bin/python3

cd /path/to/workspace/Linear_CFG/edm
export XFORMERS_DISABLED=1

"$PYTHON" "$ROOT/generate.py" --self-test
"$PYTHON" "$ROOT/generate.py" \
  --classes 0 \
  --n-samples 128 \
  --batch-size 128 \
  --verify-replay 128 \
  --output-root "$ROOT/smoke_output" \
  --overwrite
"$PYTHON" "$ROOT/analyze_and_visualize.py" \
  --generated-root "$ROOT/smoke_output" \
  --results-root "$ROOT/smoke_results" \
  --expected-classes 1 \
  --bootstrap 200
