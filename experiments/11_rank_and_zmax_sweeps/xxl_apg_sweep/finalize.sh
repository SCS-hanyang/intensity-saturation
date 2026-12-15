#!/bin/bash
#SBATCH --job-name=xxl_cfg_report
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
export MPLCONFIGDIR=/tmp/user-xxl-cfg-sweep-matplotlib
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
/path/to/workspace/.venv/bin/python /path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/xxl_apg_sweep/report.py
