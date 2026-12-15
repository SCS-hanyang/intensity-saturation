#!/bin/bash
set -euo pipefail
OP=/path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/edm2s_remaining_sweeps_v2/operations/expand_seven_20261106
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 "$OP/adopt.py"
