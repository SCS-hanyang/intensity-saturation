#!/bin/bash
set -euo pipefail
ROOT=/path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/edm2s_remaining_sweeps_v2
WORK=/path/to/workspace
PY="$WORK/.venv/bin/python"
IQA="$WORK/.venv-iqa/bin/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$WORK/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/user-edm2s-remaining-mpl
cd "$ROOT"
MODE=${1:?mode required}
HARDWARE=${2:-a40}
INDEX=${SLURM_ARRAY_TASK_ID:-0}
trap 'touch "$ROOT/PAUSE"' USR1 TERM
printf 'mode=%s hardware=%s task=%s job=%s\n' "$MODE" "$HARDWARE" "$INDEX" "$SLURM_JOB_ID"
case "$MODE" in
 benchmark)
    BATCHES=(32 64 128)
    "$PY" "$ROOT/benchmark.py" --batch "${BATCHES[$INDEX]}" --hardware "$HARDWARE"
    ;;
 select) "$PY" "$ROOT/choose_settings.py" ;;
 transfer) "$PY" "$ROOT/transfer_check.py" --hardware "$HARDWARE" --shard "$INDEX" ;;
 prefix) "$PY" "$ROOT/prefix.py" --shard "$INDEX" ;;
 smoke)
    METHODS=(interval fdg epcfg rescale)
    TASKS=(0 1 29)
    export SWEEP_METHOD=${METHODS[$((INDEX / 3))]}
    TASK=${TASKS[$((INDEX % 3))]}
    "$PY" "$ROOT/generate.py" --task "$TASK" --smoke
    "$PY" "$ROOT/evaluate.py" --task "$TASK" --smoke
    "$IQA" "$ROOT/hps.py" --task "$TASK" --smoke
    ;;
 validate_smoke) "$PY" "$ROOT/report.py" --smoke ;;
 full)
    export SWEEP_METHOD=${3:?method required}
    "$PY" "$ROOT/generate.py" --task "$INDEX"
    "$PY" "$ROOT/evaluate.py" --task "$INDEX"
    "$IQA" "$ROOT/hps.py" --task "$INDEX"
    ;;
 finalize) "$PY" "$ROOT/report.py" --method "${3:?method required}" ;;
 *) exit 2 ;;
esac
