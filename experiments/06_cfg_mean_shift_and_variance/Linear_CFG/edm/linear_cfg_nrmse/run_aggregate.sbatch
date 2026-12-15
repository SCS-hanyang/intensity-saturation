#!/bin/bash

#SBATCH --job-name=cfg_pc_plot
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0:20:00
#SBATCH --output=results/logs/aggregate_%j.out
#SBATCH --error=results/logs/aggregate_%j.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/logs

export MPLCONFIGDIR="${SCRIPT_DIR}/results/matplotlib-cache"
/path/to/workspace/.venv/bin/python aggregate.py --results-root "${SCRIPT_DIR}/results"
