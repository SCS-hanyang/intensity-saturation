#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
exec /path/to/workspace/.venv-iqa/bin/python -u /path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app17/source/evaluate_hps.py --task "$SLURM_ARRAY_TASK_ID"
