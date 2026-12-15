#!/bin/bash
#SBATCH --partition=main
#SBATCH --account=ms
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=03:00:00
#SBATCH --job-name=pc1tail
#SBATCH --output=/path/to/workspace/latent_eigenvectors_multimodel_20260917/logs/pc1tail_%x_%j.log
set -euo pipefail
export HF_HOME=/path/to/datasets/huggingface HF_HUB_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID
cd /path/to/workspace/latent_eigenvectors_multimodel_20260917
/path/to/workspace/.venv/bin/python pc1_tail_experiment.py "$@"
