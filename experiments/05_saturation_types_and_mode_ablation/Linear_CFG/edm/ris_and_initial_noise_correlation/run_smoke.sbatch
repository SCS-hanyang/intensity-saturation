#!/bin/bash

#SBATCH --job-name=ris_noise_smoke
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=smoke_results/logs/smoke_%A.out
#SBATCH --error=smoke_results/logs/smoke_%A.err

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SCRIPT_DIR}"
mkdir -p smoke_results/logs

uv run python selftest.py
uv run python analyze.py \
  --data-root /path/to/outputs/Covariance_ImageNetGenerated \
  --results-root "${SCRIPT_DIR}/smoke_results" \
  --classes 0 \
  --max-samples 1000 \
  --batch-size 250 \
  --device cpu \
  --overwrite
uv run python validate.py \
  --results-root "${SCRIPT_DIR}/smoke_results" \
  --expected-classes 1
uv run python aggregate.py \
  --results-root "${SCRIPT_DIR}/smoke_results" \
  --class-bootstrap 100 \
  --two-way-bootstrap 50 \
  --permutations 5
uv run python validate.py \
  --results-root "${SCRIPT_DIR}/smoke_results" \
  --expected-classes 1 \
  --require-tables
uv run python visualize.py \
  --data-root /path/to/outputs/Covariance_ImageNetGenerated \
  --results-root "${SCRIPT_DIR}/smoke_results"

