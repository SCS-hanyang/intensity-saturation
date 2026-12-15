#!/bin/bash
#SBATCH --job-name=edm2-linearity-5k-plot
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm2/linearity_pilot/%j_summary.out
#SBATCH --error=/path/to/workspace/Linear_CFG/edm2/linearity_pilot/%j_summary.err
set -euo pipefail
cd /path/to/workspace/Linear_CFG/edm2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
/path/to/workspace/.venv/bin/python -u linearity_pilot/extend_5000.py --aggregate
