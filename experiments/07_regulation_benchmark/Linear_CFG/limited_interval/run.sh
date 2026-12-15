#!/usr/bin/env bash
set -euo pipefail
cd /path/to/workspace/Linear_CFG/limited_interval
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 XFORMERS_DISABLED=1
export MPLCONFIGDIR="$PWD/.mplcache"
exec /path/to/workspace/.venv/bin/python -u "$@"
