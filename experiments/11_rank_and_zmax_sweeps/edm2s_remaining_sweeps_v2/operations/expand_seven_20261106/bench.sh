#!/bin/bash
set -euo pipefail
ROOT=/path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/edm2s_remaining_sweeps_v2
WORK=/path/to/workspace
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$WORK/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/user-retune-seven
"$WORK/.venv/bin/python" "$ROOT/operations/expand_seven_20261106/bench.py" "$1"
