#!/bin/bash
#SBATCH --job-name=eq_effect_aggregate
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/effect_aggregate_%j.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm/equation_accuracy/logs/effect_aggregate_%j.err

set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/equation_accuracy
PYTHON=/path/to/workspace/.venv/bin/python3
INPUT="$ROOT/results/effect_size_analysis"

"$PYTHON" "$ROOT/effect_selftest.py"
"$PYTHON" "$ROOT/effect_aggregate.py" --input-root "$INPUT" --bootstrap-reps 2000
"$PYTHON" "$ROOT/effect_plot.py" --input-root "$INPUT"
"$PYTHON" "$ROOT/effect_validate.py" --input-root "$INPUT"
"$PYTHON" "$ROOT/effect_report.py" --input-root "$INPUT"
