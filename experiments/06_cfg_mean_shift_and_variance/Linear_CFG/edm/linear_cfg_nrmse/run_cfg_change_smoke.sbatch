#!/bin/bash

#SBATCH --job-name=cfg_change_smoke
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=0:15:00
#SBATCH --output=results_cfg_change_smoke/smoke_%j.out
#SBATCH --error=results_cfg_change_smoke/smoke_%j.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results_cfg_change_smoke

/path/to/workspace/.venv/bin/python compute_cfg_change.py \
  --data-root /path/to/outputs/Covariance_ImageNetGenerated \
  --results-root "${SCRIPT_DIR}/results_cfg_change_smoke" \
  --weights 2,2.5,3,3.5,5 \
  --num-components 100 \
  --classes 7 \
  --max-samples 16 \
  --batch-size 16 \
  --ode-integration-steps 2048 \
  --device cuda \
  --overwrite
