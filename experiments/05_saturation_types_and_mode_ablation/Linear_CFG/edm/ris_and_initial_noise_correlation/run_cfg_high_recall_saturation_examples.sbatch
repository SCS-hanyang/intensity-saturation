#!/bin/bash

#SBATCH --job-name=cfg_high_recall
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH --output=results/cfg_weight_sweep_examples/logs/high_recall_%j.out
#SBATCH --error=results/cfg_weight_sweep_examples/logs/high_recall_%j.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/cfg_weight_sweep_examples/logs

uv run python plot_cfg_high_recall_saturation_examples.py --device cuda
