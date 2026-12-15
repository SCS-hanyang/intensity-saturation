#!/bin/bash
# 0 cfg-only, 1 apg-only, 2 cfg-cubic-z2, 3 cfg-cubic-z3,
# 4 apg-cubic-z2, 5 apg-cubic-z3
#SBATCH --job-name=gen_xxl
#SBATCH --account=ms
#SBATCH --output=output/%A_%a_res.txt
#SBATCH --error=output/%A_%a_err.txt
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --array=2-5
#SBATCH -t 720:00:00

set -euo pipefail
cd /path/to/workspace/Linear_CFG/edm2-xxl
METHOD="${SLURM_ARRAY_TASK_ID:-${1:-}}"
if [ -z "${METHOD}" ] || [ "${METHOD}" -lt 0 ] || [ "${METHOD}" -gt 5 ]; then
  echo "usage: sbatch run_50k_array.sh, or bash run_50k_array.sh METHOD(0..5)" >&2
  exit 2
fi
NAMES=(cfg_only apg_only cfg_cubic_z2 cfg_cubic_z3 apg_cubic_z2 apg_cubic_z3)
OUTROOT=/path/to/outputs/generated_50k_edm2-xxl
REAL="${OUTROOT}/_reference/real_inception_50k.pt"
test -f uncond_stats/basis_0-4.pt || { echo "run run_prepare_50k.sh first" >&2; exit 2; }

# A weight change must not be resumed into images generated with the old weight.
# Each array task owns exactly one method directory, so replace only that output.
METHOD_OUT="${OUTROOT}/${NAMES[$METHOD]}"
if [ -d "${METHOD_OUT}" ]; then
  echo "Removing previous output before regenerating with weight 2: ${METHOD_OUT}"
  rm -rf -- "${METHOD_OUT}"
fi

# RTX PRO 6000 Blackwell (96 GiB): batch 24 uses only ~17.6 GiB. Keep VAE
# decoding chunked separately; sampling is the throughput-critical section.
uv run generate_50k.py "${METHOD}" \
  --outroot "${OUTROOT}" --num_classes 1000 --per_class 50 \
  --batch 32 --decode_batch 16 \
  --cond_pkl pretrained/edm2-img512-xxl-0939524-0.015.pkl \
  --uncond_pkl pretrained/edm2-img512-xs-uncond-2147483-0.015.pkl \
  --basis uncond_stats/basis_0-4.pt \
  --num_steps 32 --cfg_weight 2.0 --apg_weight 2.0 \
  --apg_eta 0.0 --apg_radius 2.5 --apg_beta -0.75 \
  --apg_momentum_per eval

test -f "${REAL}" || { echo "missing ${REAL}" >&2; exit 2; }
uv run evaluate_metrics.py "${METHOD}" \
  --outroot "${OUTROOT}" --real_features "${REAL}" \
  --num 50000 --num_classes 1000 --per_class 50 --batch 64 --workers 8

uv run --with hpsv2 --with pyiqa evaluate_hps_clipiqa.py "${NAMES[$METHOD]}" \
  --root "${OUTROOT}" --output-dir hps_clipiqa_results \
  --batch 16 --workers 8
