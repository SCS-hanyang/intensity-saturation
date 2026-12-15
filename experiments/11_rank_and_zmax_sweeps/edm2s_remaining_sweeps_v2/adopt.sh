#!/bin/bash
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
ROOT=/path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/edm2s_remaining_sweeps_v2
export MPLCONFIGDIR=/tmp/user-adopt-visual-mpl
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
/path/to/workspace/.venv/bin/python "$ROOT/adopt_visual_settings.py"
