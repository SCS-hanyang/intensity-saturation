#!/bin/bash
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
ROOT=/path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/edm2s_remaining_sweeps/perceptual_tuning
export MPLCONFIGDIR=/tmp/user-perceptual-tuning-mpl
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
/path/to/workspace/.venv-iqa/bin/python "$ROOT/compare.py" --batch 64
