#!/bin/bash

#SBATCH --job-name=cfg_sweep_sigma5
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH --output=results/cfg_weight_sweep_examples/logs/sigma5_%j.out
#SBATCH --error=results/cfg_weight_sweep_examples/logs/sigma5_%j.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/cfg_weight_sweep_examples/logs

export XFORMERS_DISABLED=1
uv run python generate_cfg_weight_sweep_examples.py \
  --guidance-sigma-min 5 \
  --figure-name cfg_weight_sweep_sigma_5_20x6.png \
  --images-name generated_images_sigma_5.npz \
  --metadata-name selected_samples_sigma_5.csv \
  --manifest-name manifest_sigma_5.json
