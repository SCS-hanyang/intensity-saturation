#!/bin/bash
#SBATCH --partition=main
#SBATCH --account=ms
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=03:00:00
#SBATCH --job-name=fluxhelp
#SBATCH --output=/path/to/workspace/latent_eigenvectors_multimodel_20260917/logs/gen_fluxhelp_%j.log
set -euo pipefail
export HF_HOME=/path/to/datasets/huggingface HF_HUB_OFFLINE=1
cd /path/to/workspace/latent_eigenvectors_multimodel_20260917
/path/to/workspace/.venv/bin/python generate.py --model flux --start $1 --stop $2 --batch 4
