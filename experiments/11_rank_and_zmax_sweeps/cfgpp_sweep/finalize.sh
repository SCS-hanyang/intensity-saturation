#!/bin/bash
#SBATCH --job-name=cfgpp_report
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/user-cfgpp-sweep-report
/path/to/workspace/.venv/bin/python3 /path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/cfgpp_sweep/report.py
