#!/bin/bash

#SBATCH --job-name=ris_noise_agg
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=results/logs/aggregate_%A.out
#SBATCH --error=results/logs/aggregate_%A.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p results/logs

uv run python selftest.py
uv run python validate.py \
  --results-root "${SCRIPT_DIR}/results" \
  --expected-classes 57
uv run python aggregate.py \
  --results-root "${SCRIPT_DIR}/results" \
  --alpha 0.95 \
  --tau 0.20 \
  --class-bootstrap 2000 \
  --two-way-bootstrap 500 \
  --permutations 20 \
  --seed 20260828
uv run python validate.py \
  --results-root "${SCRIPT_DIR}/results" \
  --expected-classes 57 \
  --require-tables
uv run python visualize.py \
  --data-root /path/to/outputs/Covariance_ImageNetGenerated \
  --results-root "${SCRIPT_DIR}/results" \
  --alpha 0.95 \
  --tau 0.20
