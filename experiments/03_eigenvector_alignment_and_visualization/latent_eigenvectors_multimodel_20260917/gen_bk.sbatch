#!/bin/bash
#SBATCH --partition=node1
#SBATCH --account=ms
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:bk:1
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/workspace/latent_eigenvectors_multimodel_20260917/logs/gen_bk_%x_%A_%a.log
set -euo pipefail
export HF_HOME=/path/to/datasets/huggingface HF_HUB_OFFLINE=1
cd /path/to/workspace/latent_eigenvectors_multimodel_20260917
MODEL=$1; CHUNK=$2; BATCH=$3
START=$((SLURM_ARRAY_TASK_ID * CHUNK)); STOP=$((START + CHUNK))
nvidia-smi -L
/path/to/workspace/.venv/bin/python generate.py --model $MODEL --start $START --stop $STOP --batch $BATCH
