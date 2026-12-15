#!/bin/bash
set -uo pipefail
PY=/path/to/workspace/.venv-iqa/bin/python3
S=/path/to/workspace/Linear_CFG/cfgpp_experiment
for c in cfgpp_only cfgpp_cubic_z2; do
  $PY $S/saturation.py --run /path/to/outputs/generated_50k_edm2-xxl/$c --manifest manifest_50k.csv --subset /path/to/outputs/generated_50k_edm2-xxl/$c/selection_8k.json --out $S/saturation/50k/edm2-xxl_${c}_50k --workers 24
done
echo SATCON_DONE
