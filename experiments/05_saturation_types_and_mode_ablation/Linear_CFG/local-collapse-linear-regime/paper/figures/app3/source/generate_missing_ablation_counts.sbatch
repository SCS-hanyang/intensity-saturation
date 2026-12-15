#!/bin/bash
#SBATCH --job-name=ris50-missing
#SBATCH --partition=main
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=0-14%9
#SBATCH --output=/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app3/source/same_sign_ris_50classes/generate_%A_%a.log
set -euo pipefail
cd /path/to/workspace
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/lclr-mpl
.venv/bin/python Linear_CFG/local-collapse-linear-regime/paper/figures/app3/source/generate_missing_ablation_counts.py --task "$SLURM_ARRAY_TASK_ID"
