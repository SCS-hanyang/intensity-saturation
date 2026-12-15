#!/bin/bash
# Stage-1 sweep: 6 PC ranges x 5 z_max values = 30 array tasks.
#
# Mapping:
#   task 0..4   -> pcs 0-0, z = 1.5, 2, 2.5, 3, 5
#   task 5..9   -> pcs 0-1, z = 1.5, 2, 2.5, 3, 5
#   ...
#   task 25..29 -> pcs 0-9, z = 1.5, 2, 2.5, 3, 5
#
# Default is CFG+cubic, the original method. To run a separate APG sweep:
#   sbatch --export=ALL,GUIDANCE=apg run_tuning_stage1_array.sh

#SBATCH --job-name=tune1
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:bk:1
#SBATCH --time=96:00:00
#SBATCH --array=0-29%8
#SBATCH --output=output/%A_%a_tune1_res.txt
#SBATCH --error=output/%A_%a_tune1_err.txt

set -euo pipefail
cd /path/to/workspace/Linear_CFG/edm2

PYTHON=/path/to/workspace/.venv/bin/python3
TASK="${SLURM_ARRAY_TASK_ID:-${1:-}}"
GUIDANCE="${GUIDANCE:-cfg}"
OUTROOT="${OUTROOT:-/path/to/outputs/generated_cubic_tuning_stage1}"
REAL_FEATURES=/path/to/outputs/generated_50k/_reference/real_inception_50k.pt
PCS_SPECS=(0-0 0-1 0-2 0-3 0-4 0-9)
Z_VALUES=(1.5 2 2.5 3 5)

case "$TASK" in
    ''|*[!0-9]*)
        echo "TASK must be an integer in 0..29" >&2
        exit 2
        ;;
esac
if [ "$TASK" -lt 0 ] || [ "$TASK" -ge 30 ]; then
    echo "TASK must be in 0..29, got $TASK" >&2
    exit 2
fi
if [ "$GUIDANCE" != cfg ] && [ "$GUIDANCE" != apg ]; then
    echo "GUIDANCE must be cfg or apg, got $GUIDANCE" >&2
    exit 2
fi

PC_INDEX=$((TASK / 5))
Z_INDEX=$((TASK % 5))
PCS="${PCS_SPECS[$PC_INDEX]}"
Z_MAX="${Z_VALUES[$Z_INDEX]}"
BASIS="edm2-img512-s-uncond/basis_${PCS}.pt"

if [ ! -f "$BASIS" ]; then
    echo "missing $BASIS; run: sbatch run_prepare_tuning_stage1.sh" >&2
    exit 2
fi
if [ ! -f "$REAL_FEATURES" ]; then
    echo "missing real feature bank: $REAL_FEATURES" >&2
    exit 2
fi

RUN_NAME=$("$PYTHON" -c \
    "import tuning_stage1_common as p; print(p.run_name('$GUIDANCE', '$PCS', $Z_MAX))")
RUN_DIR="$OUTROOT/$RUN_NAME"

echo "task=$TASK guidance=$GUIDANCE pcs=$PCS z_max=$Z_MAX"
echo "classes=floor(999*i/100), i=0..99; 100 classes x 50 = 5000"
echo "run_dir=$RUN_DIR"

"$PYTHON" generate_tuning_stage1.py \
    --guidance "$GUIDANCE" \
    --pcs "$PCS" \
    --z_max "$Z_MAX" \
    --basis "$BASIS" \
    --outroot "$OUTROOT" \
    --batch 32 \
    --decode_batch 16 \
    --resume

"$PYTHON" evaluate_tuning_stage1.py \
    --run_dir "$RUN_DIR" \
    --real_features "$REAL_FEATURES" \
    --batch 64 \
    --workers 8 \
    --pr_k 3

echo "complete: $RUN_NAME"
