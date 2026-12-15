#!/bin/bash
#SBATCH --job-name=apg_a40_bench
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --nodelist=gpu-node
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=00:30:00
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/user-apg-a40-bench
cd /path/to/workspace/Linear_CFG/edm2
/path/to/workspace/.venv/bin/python3 /path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/apg_sweep/benchmark_a40/worker.py --worker "$SLURM_ARRAY_TASK_ID"
