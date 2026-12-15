#!/usr/bin/env bash
#SBATCH --job-name=centered-u-ris
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/logs/analyze_%j.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/logs/analyze_%j.err

set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation
PYTHON=/path/to/workspace/.venv/bin/python3

cd "$ROOT"
"$PYTHON" analyze_and_visualize.py \
  --results-root "$ROOT/results"
