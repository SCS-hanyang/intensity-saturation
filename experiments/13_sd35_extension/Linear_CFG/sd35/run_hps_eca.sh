#!/usr/bin/env bash
# Slurm array (0-3): HPSv2.1 + ECA@10 for one method on the first LIMIT prompts (.venv-iqa).

#SBATCH --job-name=sd35-hps-eca
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd35/output/%A_%a_hps_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd35/output/%A_%a_hps_err.txt
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 06:00:00

set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/path/to/workspace/Linear_CFG}
PYTHON_IQA=${PYTHON_IQA:-/path/to/workspace/.venv-iqa/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd35}
COCO_PROMPTS=${COCO_PROMPTS:-${OUTROOT}/_reference/prompts/coco30k.jsonl}
LIMIT=${LIMIT:?LIMIT (number of prompts) is required}
METHOD_NAMES=(cfg cfg_cubic_z15 cfg_cubic_z2 cfg_cubic_z25)
METHOD=${METHOD_NAMES[${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}]}
export HF_HOME=${HF_HOME:-/path/to/datasets/huggingface}
cd "${PROJECT_ROOT}"
"${PYTHON_IQA}" sd35/evaluate_hps_eca.py "${METHOD}" \
    --outroot "${OUTROOT}" --prompts "${COCO_PROMPTS}" --limit "${LIMIT}" --batch 32 --workers 8
