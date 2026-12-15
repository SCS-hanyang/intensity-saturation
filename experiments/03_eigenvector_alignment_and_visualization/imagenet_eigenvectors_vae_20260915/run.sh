#!/bin/bash
#SBATCH --partition=main
#SBATCH --account=ms
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --array=0-2%3
#SBATCH --job-name=imagenet-pc-vae
#SBATCH --output=/path/to/workspace/imagenet_eigenvectors_vae_20260915/%A_%a.log
set -euo pipefail
export MPLCONFIGDIR=/tmp/imagenet-pc-mpl-${SLURM_ARRAY_TASK_ID}
export HF_HUB_OFFLINE=1
/path/to/workspace/.venv/bin/python /path/to/workspace/imagenet_eigenvectors_vae_20260915/visualize.py "${SLURM_ARRAY_TASK_ID}"
