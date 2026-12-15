#!/usr/bin/env bash
set -euo pipefail
cd /path/to/workspace/Linear_CFG/limited_interval_eval
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 XFORMERS_DISABLED=1
export MPLCONFIGDIR="$PWD/.mplcache"
TASK=$1
METHOD=$2
RUN="/path/to/outputs/generated_50k_limited_interval/$METHOD"
if [[ $TASK == extra ]]; then
 exec /path/to/workspace/.venv/bin/python -u /path/to/workspace/Linear_CFG/cfgpp_lam0p09_metrics/eval_extra.py --run "$RUN" --out "$PWD/results" --batch 32 --workers 4
else
 exec /path/to/workspace/.venv-iqa/bin/python -u pr_hps.py --run "$RUN" --task "$TASK"
fi
