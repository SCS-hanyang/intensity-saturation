#!/bin/bash
set -uo pipefail
PY=/path/to/workspace/.venv-iqa/bin/python3
D=/path/to/workspace/Linear_CFG/edm/intensity_saturation
for m in generated_50k generated_50k_edm2-xxl generated_50k_dit-xl2; do
  for c in cfgpp_only cfgpp_cubic_z2 cfgpp_cubic_z1p5; do
    $PY $D/compute_clip.py --root /path/to/outputs/$m/$c --manifest manifest_8k.csv --out $D/results/main/$m/$c.csv --workers 16
  done
done
echo MAIN_DONE
