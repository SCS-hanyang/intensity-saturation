#!/bin/bash
#SBATCH --account=ms
#SBATCH --partition=main
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -euo pipefail
ROOT=/path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/edm2s_remaining_sweeps/perceptual_tuning
WORK=/path/to/workspace
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$WORK/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 XFORMERS_DISABLED=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/user-perceptual-tuning-mpl
BATCHES=(128 256 512)
BATCH=${BATCHES[${SLURM_ARRAY_TASK_ID:?}]}
"$WORK/.venv/bin/python" "$ROOT/generate_candidates.py" --batch "$BATCH"
"$WORK/.venv-iqa/bin/python" "$ROOT/compare.py" --batch "$BATCH"
