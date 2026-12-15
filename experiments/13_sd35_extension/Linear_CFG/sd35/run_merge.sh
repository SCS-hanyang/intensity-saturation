#!/usr/bin/env bash
# Merge per-range configs into config.json per method and verify image counts.

#SBATCH --job-name=sd35-merge
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd35/output/%A_merge_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd35/output/%A_merge_err.txt
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 02:00:00

set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/path/to/workspace/Linear_CFG}
EDM2_REPO=${EDM2_REPO:-${PROJECT_ROOT}/edm2}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd35}
COCO_PROMPTS=${COCO_PROMPTS:-${OUTROOT}/_reference/prompts/coco30k.jsonl}
export PYTHONPATH="${PROJECT_ROOT}:${EDM2_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
"${PYTHON}" -m sd35.merge_configs --outroot "${OUTROOT}" --prompts "${COCO_PROMPTS}" ${LIMIT:+--limit "${LIMIT}"}
