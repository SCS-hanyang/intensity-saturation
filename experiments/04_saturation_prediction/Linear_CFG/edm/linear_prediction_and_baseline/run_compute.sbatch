#!/bin/bash
#SBATCH --job-name=lin_vs_baseline
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=results/logs/compute_%A.out
#SBATCH --error=results/logs/compute_%A.err
set -euo pipefail
SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/logs
python compute_linear_and_baseline.py --device cuda --batch-size 256 --overwrite
python aggregate_linear_and_baseline.py
