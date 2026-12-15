#!/bin/bash
#SBATCH --job-name=ris50-figures
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --output=/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app3/source/same_sign_ris_50classes/finalize_%j.log
set -euo pipefail
cd /path/to/workspace
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/lclr-mpl
.venv/bin/python Linear_CFG/local-collapse-linear-regime/paper/figures/app3/source/update_50class_figures.py --stage curves
