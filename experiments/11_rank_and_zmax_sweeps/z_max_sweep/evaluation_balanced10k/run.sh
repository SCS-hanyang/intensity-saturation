#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
cd /path/to/workspace
exec .venv/bin/python -u z_max_sweep/evaluate_balanced10k.py "$@"
