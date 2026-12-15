#!/bin/bash
# 0 cfg-only, 1 apg-only, 2 cfg-cubic-z2, 3 cfg-cubic-z3,
# 4 apg-cubic-z2, 5 apg-cubic-z3
#SBATCH --job-name=gen_dit
#SBATCH --account=ms
#SBATCH --output=output/%A_%a_res.txt
#SBATCH --error=output/%A_%a_err.txt
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:bk:1
#SBATCH --array=0-5
#SBATCH -t 720:00:00

set -euo pipefail
cd /path/to/workspace/Linear_CFG/dit-xl2
METHOD="${SLURM_ARRAY_TASK_ID:-${1:-}}"
if [ -z "${METHOD}" ] || [ "${METHOD}" -lt 0 ] || [ "${METHOD}" -gt 5 ]; then
  echo "usage: sbatch run_50k_array.sh, or bash run_50k_array.sh METHOD(0..5)" >&2
  exit 2
fi
NAMES=(cfg_only apg_only cfg_cubic_z2 cfg_cubic_z3 apg_cubic_z2 apg_cubic_z3)
OUTROOT=/path/to/outputs/generated_50k_dit-xl2
REAL="${OUTROOT}/_reference/real_inception_50k.pt"
test -f uncond_stats/basis_0-4.pt || { echo "run run_prepare_50k.sh first" >&2; exit 2; }

# CFG/APG concatenates conditional and unconditional inputs, so transformer
# batch is effectively 2x this value. Decode separately to cap VAE memory.
uv run generate_50k.py "${METHOD}" \
  --model pretrained/DiT-XL-2-512 --basis uncond_stats/basis_0-4.pt \
  --outroot "${OUTROOT}" --num_classes 1000 --per_class 50 \
  --batch 64 --decode_batch 16 --num_steps 250 \
  --cfg_weight 4.0 --apg_weight 4.0 \
  --apg_eta 0.0 --apg_radius 2.5 --apg_beta -0.75 --resume

test -f "${REAL}" || { echo "missing ${REAL}" >&2; exit 2; }
uv run evaluate_metrics.py "${METHOD}" \
  --outroot "${OUTROOT}" --real_features "${REAL}" \
  --num 50000 --num_classes 1000 --per_class 50 --batch 64 --workers 8

uv run --with hpsv2 --with pyiqa evaluate_hps_clipiqa.py "${NAMES[$METHOD]}" \
  --root "${OUTROOT}" --output-dir hps_clipiqa_results \
  --batch 16 --workers 8
