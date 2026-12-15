#!/usr/bin/env bash
set -euo pipefail
cd /path/to/workspace/Linear_CFG/cfg_weight_sweep
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 XFORMERS_DISABLED=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/path/to/workspace/Linear_CFG/cfg_weight_sweep/.mplcache
PY=/path/to/workspace/.venv/bin/python
hostname; nvidia-smi -L || true; date
case "$1" in
  generate)  exec $PY generate_sweep.py --task "${2:-$SLURM_ARRAY_TASK_ID}" --batch 128 ;;
  evaluate)  exec $PY evaluate_sweep.py --task "${2:-$SLURM_ARRAY_TASK_ID}" --batch 64 --workers 8 ;;
  summarize) exec $PY summarize.py ;;
  *) exit 2 ;;
esac
