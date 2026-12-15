#!/bin/bash
# Run after all 30 array tasks finish.
#SBATCH --job-name=tune1_sum
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:bk:1
#SBATCH --time=96:00:00
#SBATCH --output=output/%j_tune1_summary_res.txt
#SBATCH --error=output/%j_tune1_summary_err.txt

set -euo pipefail
cd /path/to/workspace/Linear_CFG/edm2

PYTHON=/path/to/workspace/.venv/bin/python3
GUIDANCE="${GUIDANCE:-cfg}"
OUTROOT="${OUTROOT:-/path/to/outputs/generated_cubic_tuning_stage1}"

"$PYTHON" evaluate_tuning_stage1.py \
    --summarize \
    --guidance "$GUIDANCE" \
    --root "$OUTROOT"
