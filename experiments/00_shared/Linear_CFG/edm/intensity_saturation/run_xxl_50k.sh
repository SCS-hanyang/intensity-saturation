#!/bin/bash
set -uo pipefail
PY=/path/to/workspace/.venv-iqa/bin/python3
D=/path/to/workspace/Linear_CFG/edm/intensity_saturation
for c in cfgpp_only cfgpp_cubic_z2; do
  $PY $D/compute_clip.py --root /path/to/outputs/generated_50k_edm2-xxl/$c --manifest manifest_50k.csv --all --out $D/results/main/generated_50k_edm2-xxl/${c}_50k.csv --workers 24
done
echo XXL50K_DONE
