#!/bin/bash

#SBATCH --job-name=cfg_change_plot
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0:20:00
#SBATCH --output=results_cfg_change/logs/aggregate_%j.out
#SBATCH --error=results_cfg_change/logs/aggregate_%j.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results_cfg_change/logs

export MPLCONFIGDIR="${SCRIPT_DIR}/results_cfg_change/matplotlib-cache"
/path/to/workspace/.venv/bin/python aggregate_cfg_change.py \
  --results-root "${SCRIPT_DIR}/results_cfg_change"
