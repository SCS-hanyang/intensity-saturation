#!/bin/bash
set -euo pipefail
ROOT=/path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/edm2s_remaining_sweeps_v2
OP="$ROOT/operations/expand_seven_20261106"
WORK=/path/to/workspace
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$WORK/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/user-expand-seven
trap 'touch "$ROOT/PAUSE"' USR1 TERM
MODE=$1
HARDWARE=$2
INDEX=${SLURM_ARRAY_TASK_ID:-0}
if [[ "$MODE" == prefix ]]; then
 "$WORK/.venv/bin/python" "$OP/runner.py" prefix --hardware "$HARDWARE" --shard "$INDEX"
else
 export SWEEP_METHOD=$3
 "$WORK/.venv/bin/python" "$OP/runner.py" generate --hardware "$HARDWARE" --method "$SWEEP_METHOD" --task "$INDEX"
 "$WORK/.venv/bin/python" "$ROOT/evaluate.py" --task "$INDEX"
 "$WORK/.venv-iqa/bin/python" "$ROOT/hps.py" --task "$INDEX"
fi
