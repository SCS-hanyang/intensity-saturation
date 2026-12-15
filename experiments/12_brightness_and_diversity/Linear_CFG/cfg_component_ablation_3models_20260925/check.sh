#!/usr/bin/env bash
set -euo pipefail
cd /path/to/workspace/Linear_CFG/cfg_component_ablation_3models_20260925
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
if [[ "$(hostname -s)" == node2 ]]; then
 /path/to/workspace/.venv-iqa/bin/python -u -c 'import pipeline as p; assert all(p.audit(c) for c in p.NODE2_CASES); print("LOCAL_INPUTS_VALIDATED")'
 ./run.sh smoke --case edm2xxl_only
 ./run.sh smoke --case dit_only
else
 /path/to/workspace/.venv-iqa/bin/python -u -c 'import pipeline as p; assert p.audit("edm2s_only") and p.audit("edm2s_cubic"); print("LOCAL_INPUTS_VALIDATED")'
 ./run.sh smoke --case edm2s_only
fi
