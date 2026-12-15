#!/usr/bin/env bash
# Summary table and paired-vs-CFG statistics for the first LIMIT prompts.

#SBATCH --job-name=sd35-summary
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd35/output/%A_summary_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd35/output/%A_summary_err.txt
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 01:00:00

set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/path/to/workspace/Linear_CFG}
EDM2_REPO=${EDM2_REPO:-${PROJECT_ROOT}/edm2}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd35}
LIMIT=${LIMIT:?LIMIT (number of prompts) is required}
export PYTHONPATH="${PROJECT_ROOT}:${EDM2_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
"${PYTHON}" -m sd35.summarize --outroot "${OUTROOT}" --n "${LIMIT}"
cp "${OUTROOT}/results_n${LIMIT}.md" "${PROJECT_ROOT}/sd35/output/results_n${LIMIT}.md"
