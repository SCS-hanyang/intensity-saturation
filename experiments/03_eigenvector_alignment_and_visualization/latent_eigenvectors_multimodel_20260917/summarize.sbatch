#!/bin/bash
#SBATCH --partition=node1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=summarize
#SBATCH --output=/path/to/workspace/latent_eigenvectors_multimodel_20260917/logs/summarize_%j.log
set -euo pipefail
export MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID
cd /path/to/workspace/latent_eigenvectors_multimodel_20260917
/path/to/workspace/.venv/bin/python summarize.py
