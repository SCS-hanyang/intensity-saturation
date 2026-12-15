#!/bin/bash
#SBATCH --job-name=dit_hps_dino
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --array=0-5%4
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/dit-xl2/method_performance/logs/%A_%a.out
#SBATCH --error=/path/to/workspace/Linear_CFG/dit-xl2/method_performance/logs/%A_%a.err

set -euo pipefail
HERE=/path/to/workspace/Linear_CFG/dit-xl2/method_performance
METHODS=(cfg_only cfg_cubic_z2 cfg_cubic_z3 apg_only apg_cubic_z2 apg_cubic_z3)
mkdir -p "${HERE}/logs" "${HERE}/intermediate"
cd "${HERE}"
/path/to/workspace/.venv-iqa/bin/python evaluate_hps_fddino.py \
  "${METHODS[${SLURM_ARRAY_TASK_ID}]}" \
  --root /path/to/outputs/generated_50k_dit-xl2 \
  --output-dir "${HERE}/intermediate" \
  --batch 16 --workers 6
