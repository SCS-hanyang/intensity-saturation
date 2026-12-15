#!/usr/bin/env bash
# Slurm array (0-3): FID/P/R/IS/CLIP/saturation/contrast for one method on the first LIMIT prompts.

#SBATCH --job-name=sd35-evaluate
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd35/output/%A_%a_evaluate_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd35/output/%A_%a_evaluate_err.txt
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 12:00:00

set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/path/to/workspace/Linear_CFG}
EDM2_REPO=${EDM2_REPO:-${PROJECT_ROOT}/edm2}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd35}
COCO_PROMPTS=${COCO_PROMPTS:-${OUTROOT}/_reference/prompts/coco30k.jsonl}
REAL_FEATURES=${REAL_FEATURES:-${OUTROOT}/_reference/coco2017_val_inception_1024.pt}
LIMIT=${LIMIT:?LIMIT (number of prompts) is required}
METHOD_INDEX=${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}
export HF_HOME=${HF_HOME:-/path/to/datasets/huggingface}
export PYTHONPATH="${PROJECT_ROOT}:${EDM2_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
[[ -s "${REAL_FEATURES}" ]] || { echo "real features not found: ${REAL_FEATURES}" >&2; exit 2; }
"${PYTHON}" -m sd35.evaluate "${METHOD_INDEX}" \
    --outroot "${OUTROOT}" --coco_prompts "${COCO_PROMPTS}" --real_features "${REAL_FEATURES}" \
    --limit "${LIMIT}" --batch 32 --workers 8
