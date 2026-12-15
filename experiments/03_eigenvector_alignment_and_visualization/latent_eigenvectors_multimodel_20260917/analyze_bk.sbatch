#!/bin/bash
#SBATCH --partition=node1
#SBATCH --account=ms
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:bk:1
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/workspace/latent_eigenvectors_multimodel_20260917/logs/analyze_bk_%x_%j.log
set -euo pipefail
export HF_HOME=/path/to/datasets/huggingface HF_HUB_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID
cd /path/to/workspace/latent_eigenvectors_multimodel_20260917
MODEL=$1; shift
if [ "$MODEL" != "sd2.1-base(ref)" ]; then
  /path/to/workspace/.venv/bin/python eigen.py --model "$MODEL"
fi
/path/to/workspace/.venv/bin/python visualize.py --model "$MODEL" "$@"
