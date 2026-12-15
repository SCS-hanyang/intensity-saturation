#!/usr/bin/env bash
# COCO 2017 val Inception reference at the SD-3.5 output resolution (1024).

#SBATCH --job-name=sd35-realref
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd35/output/%A_realref_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd35/output/%A_realref_err.txt
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 06:00:00

set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/path/to/workspace/Linear_CFG}
EDM2_REPO=${EDM2_REPO:-${PROJECT_ROOT}/edm2}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd35}
RESOLUTION=${RESOLUTION:-1024}
COCO_ANN=${COCO_ANN:-/path/to/datasets/coco/annotations/captions_val2017.json}
COCO_IMAGES=${COCO_IMAGES:-/path/to/datasets/coco/val2017}
OUT=${REAL_FEATURES:-${OUTROOT}/_reference/coco2017_val_inception_${RESOLUTION}.pt}
export HF_HOME=${HF_HOME:-/path/to/datasets/huggingface}
export PYTHONPATH="${PROJECT_ROOT}:${EDM2_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
if [[ -s "${OUT}" ]]; then echo "reference exists: ${OUT}"; exit 0; fi
"${PYTHON}" -m sd21.prepare_real_reference \
    --coco_annotations "${COCO_ANN}" --coco_images "${COCO_IMAGES}" \
    --out "${OUT}" --resolution "${RESOLUTION}" --batch 32 --workers 16
