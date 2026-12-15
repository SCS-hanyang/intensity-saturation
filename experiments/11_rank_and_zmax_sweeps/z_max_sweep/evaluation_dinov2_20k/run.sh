#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
cd /path/to/workspace
exec .venv/bin/python -u z_max_sweep/evaluate_dinov2_20k.py --rank "$SLURM_ARRAY_TASK_ID" --world 11
