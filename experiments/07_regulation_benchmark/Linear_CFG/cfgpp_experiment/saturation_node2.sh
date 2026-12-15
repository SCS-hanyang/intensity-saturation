#!/usr/bin/env bash
#SBATCH -p node2 -J sat_node2 --cpus-per-task=8 --mem=8G --time=02:00:00
#SBATCH -o /path/to/workspace/Linear_CFG/cfgpp_experiment/logs/sat_node2_%a.log
set -euo pipefail
cd /path/to/workspace/Linear_CFG/cfgpp_experiment
FOLDERS=(generated_50k generated_50k_edm2-xxl generated_50k_dit-xl2)
METHODS=(cfg_only cfg_cubic_z2 apg_only apg_cubic_z2)
F=${FOLDERS[$((SLURM_ARRAY_TASK_ID / 4))]}; M=${METHODS[$((SLURM_ARRAY_TASK_ID % 4))]}
echo "$(hostname) $F/$M"
/path/to/workspace/.venv/bin/python saturation.py --run /path/to/outputs/$F/$M --manifest manifest.csv \
  --subset assets/selection_8k.json --out saturation/node2_${F}_${M} --workers 8
