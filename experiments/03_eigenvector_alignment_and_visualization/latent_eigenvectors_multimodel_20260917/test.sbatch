#!/bin/bash
#SBATCH --partition=main
#SBATCH --account=ms
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=00:30:00
#SBATCH --job-name=eig-test
#SBATCH --output=/path/to/workspace/latent_eigenvectors_multimodel_20260917/logs/test_%j.log
set -euo pipefail
export HF_HOME=/path/to/datasets/huggingface HF_HUB_OFFLINE=1
cd /path/to/workspace/latent_eigenvectors_multimodel_20260917
nvidia-smi -L
/path/to/workspace/.venv/bin/python generate.py --outdir /path/to/outputs/latent_eigvec_tmp_20260917/_test "$@"
