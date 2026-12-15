#!/usr/bin/env bash
set -euo pipefail
cd /path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app15/source
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/app15-matplotlib
/path/to/workspace/.venv-iqa/bin/python -u aggregate_cfg_l_5pct.py
/path/to/workspace/.venv-iqa/bin/python plot_quality_change_5pct.py
