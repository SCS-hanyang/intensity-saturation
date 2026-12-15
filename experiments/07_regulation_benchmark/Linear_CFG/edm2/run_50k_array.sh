#!/bin/bash
# Generate and evaluate the sampler variants, one per GPU, in parallel.
#
#   sbatch run_prepare_50k.sh      # once, first
#   sbatch run_50k_array.sh        # one array task per method, one GPU each
#
# The array index is the method index:
#   0 cfg_only        1 apg_only
#   2 cfg_dt          3 cfg_ours_k0.95   4 cfg_ours_k0.90
#   5 apg_dt          6 apg_ours_k0.95   7 apg_ours_k0.90
#   8 cfg_cubic_z2    9 cfg_cubic_z3    10 cfg_cubic_z5
#   11 apg_cubic_z2    12 apg_cubic_z3   13 apg_cubic_z5
#
# Methods 0-7 have already been generated and evaluated. To run only the six
# cubic damping methods without touching them:
#   sbatch --array=8-13 run_50k_array.sh
# To run only APG + cubic damping:
#   sbatch --array=11-13 run_50k_array.sh
#
# Methods 8-13 damp over the whole schedule; the sigma window is off by default.
# To measure what the part below the linear regime contributes, run one of them
# again with the window on. It writes to <name>_sig8.28, so it cannot overwrite
# the canonical run, and evaluate_metrics.py takes it with --images:
#   cd /path/to/workspace/Linear_CFG/edm2
#   uv run generate_50k_variants.py 9 --cubic_sigma_min 8.28
#   uv run evaluate_metrics.py --images /path/to/outputs/generated_50k/cfg_cubic_z3_sig8.28
#
# A command line --array overrides the directive below, so subsets need no edit:
#   sbatch run_50k_array.sh                  # 0-13
#   sbatch --array=0 run_50k_array.sh        # method 0 only
#   sbatch --array=0,3,6 run_50k_array.sh    # methods 0, 3 and 6
#   sbatch --array=0-13%4 run_50k_array.sh   # all of them, at most four at a time
#   sbatch run_50k_array.sh 3                # single job, no array, method 3
#
# To time one method before committing the whole grid:
#   cd /path/to/workspace/Linear_CFG/edm2
#   uv run generate_50k_variants.py 6 --benchmark 32

#SBATCH --job-name=gen50k
#SBATCH --account=ms
#SBATCH --output=output/%A_%a_res.txt
#SBATCH --error=output/%A_%a_err.txt
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --array=0-13
#SBATCH -t 720:00:00

set -euo pipefail
hostname
cd /path/to/workspace/Linear_CFG/edm2

# Array task id when submitted as an array, otherwise the first argument.
METHOD="${SLURM_ARRAY_TASK_ID:-${1:-}}"
if [ -z "${METHOD}" ]; then
    echo "no method index given." >&2
    echo "  sbatch run_50k_array.sh              # all fourteen" >&2
    echo "  sbatch --array=0,3 run_50k_array.sh  # a subset" >&2
    echo "  sbatch run_50k_array.sh 3            # one method, no array" >&2
    exit 2
fi

OUTROOT=/path/to/outputs/generated_50k
REAL_FEATURES="${OUTROOT}/_reference/real_inception_50k.pt"
SHRINK_PCS=0-4
NUM_CLASSES=1000
PER_CLASS=50
if [ "$((NUM_CLASSES * PER_CLASS))" -ne 50000 ]; then
    echo "invalid class layout: ${NUM_CLASSES} classes x ${PER_CLASS} per class" >&2
    exit 2
fi

echo "=== method ${METHOD}: generate ==="
uv run generate_50k_variants.py "${METHOD}" \
    --outroot "${OUTROOT}" \
    --num_classes "${NUM_CLASSES}" \
    --per_class "${PER_CLASS}" \
    --batch 32 \
    --decode_batch 16 \
    --cond_pkl pretrained/edm2-img512-s-2147483-0.070.pkl \
    --uncond_pkl pretrained/edm2-img512-s-uncond-2147483-0.070.pkl \
    --basis "edm2-img512-s-uncond/basis_${SHRINK_PCS}.pt" \
    --num_steps 32 \
    --pc_sigma_min 8.28 \
    --cfg_weight 4.0 \
    --apg_weight 4.0 \
    --apg_eta 0.0 \
    --apg_radius 2.5 \
    --apg_beta -0.75 \
    --apg_momentum_per eval \
    --resume

if [ ! -f "${REAL_FEATURES}" ]; then
    echo "real feature bank missing at ${REAL_FEATURES}; run run_prepare_50k.sh."
    echo "generation for method ${METHOD} is complete, evaluation skipped."
    exit 0
fi

echo "=== method ${METHOD}: evaluate ==="
uv run evaluate_metrics.py "${METHOD}" \
    --outroot "${OUTROOT}" \
    --real_features "${REAL_FEATURES}" \
    --num 50000 \
    --num_classes "${NUM_CLASSES}" \
    --per_class "${PER_CLASS}" \
    --batch 64 \
    --workers 8 \
    --pr_k 3

echo "method ${METHOD} complete"
# After the tasks finish, collect the comparison table:
#   uv run evaluate_metrics.py --summarize --outroot /path/to/outputs/generated_50k
exit 0
