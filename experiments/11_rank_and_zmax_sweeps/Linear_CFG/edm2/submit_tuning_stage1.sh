#!/bin/bash
# Submit preparation, the 30-cell array, and summary with afterok dependencies.
#SBATCH --job-name=submit
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:bk:1
#SBATCH --time=96:00:00
#SBATCH --output=output/%A_%a_submit_res.txt
#SBATCH --error=output/%A_%a_submit_err.txt


set -euo pipefail
cd /path/to/workspace/Linear_CFG/edm2

GUIDANCE="${GUIDANCE:-cfg}"
OUTROOT="${OUTROOT:-/path/to/outputs/generated_cubic_tuning_stage1}"
if [ "$GUIDANCE" != cfg ] && [ "$GUIDANCE" != apg ]; then
    echo "GUIDANCE must be cfg or apg, got $GUIDANCE" >&2
    exit 2
fi

PREP_JOB=$(sbatch --parsable run_prepare_tuning_stage1.sh)
ARRAY_JOB=$(sbatch --parsable \
    --dependency="afterok:${PREP_JOB}" \
    --export="ALL,GUIDANCE=${GUIDANCE},OUTROOT=${OUTROOT}" \
    run_tuning_stage1_array.sh)
SUMMARY_JOB=$(sbatch --parsable \
    --dependency="afterok:${ARRAY_JOB}" \
    --export="ALL,GUIDANCE=${GUIDANCE},OUTROOT=${OUTROOT}" \
    run_summarize_tuning_stage1.sh)

echo "prepare job: $PREP_JOB"
echo "array job:   $ARRAY_JOB"
echo "summary job: $SUMMARY_JOB"
