#!/bin/bash
#SBATCH --job-name=eq_accuracy_aggregate
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/aggregate_%j.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/aggregate_%j.err

set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/equation_accuracy
PYTHON=/path/to/workspace/.venv/bin/python3

"$PYTHON" "$ROOT/selftest.py"
"$PYTHON" "$ROOT/aggregate.py" --results-root "$ROOT/results" --bootstrap-reps 2000
"$PYTHON" "$ROOT/plot.py" --results-root "$ROOT/results"
"$PYTHON" "$ROOT/validate_results.py"
