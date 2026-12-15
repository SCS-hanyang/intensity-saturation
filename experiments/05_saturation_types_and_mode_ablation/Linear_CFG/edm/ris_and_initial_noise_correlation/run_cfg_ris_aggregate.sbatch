#!/bin/bash

#SBATCH --job-name=cfg_ris_agg
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=results/cfg_ris_mask_prediction/logs/aggregate_%j.out
#SBATCH --error=results/cfg_ris_mask_prediction/logs/aggregate_%j.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/cfg_ris_mask_prediction/logs

uv run python aggregate_cfg_ris_masks.py \
  --results-root "${SCRIPT_DIR}/results/cfg_ris_mask_prediction" \
  --expected-classes 57 \
  --expected-samples-per-class 10000
