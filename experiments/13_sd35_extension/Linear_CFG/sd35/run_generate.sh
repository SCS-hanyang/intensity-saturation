#!/usr/bin/env bash
# Slurm array worker: one (method, prompt range) chunk of the COCO-30k generation.
# CHUNKS is a space-separated list of range boundaries; with M methods, task i
# handles method (i mod M) on range [CHUNKS[i div M], CHUNKS[i div M + 1]).
# Chunk-major ordering lets the pilot range of every method finish first.

#SBATCH --job-name=sd35-generate
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd35/output/%A_%a_generate_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd35/output/%A_%a_generate_err.txt
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:bk:1
#SBATCH -t 96:00:00

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/path/to/workspace/Linear_CFG}
EDM2_REPO=${EDM2_REPO:-${PROJECT_ROOT}/edm2}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd35}
STATS_DIR=${STATS_DIR:-${OUTROOT}/_reference/uncond_stats}
BASIS=${BASIS:-${STATS_DIR}/basis_0-4.pt}
COCO_PROMPTS=${COCO_PROMPTS:-${OUTROOT}/_reference/prompts/coco30k.jsonl}
MODEL=${MODEL:-stabilityai/stable-diffusion-3.5-medium}
NUM_STEPS=${NUM_STEPS:-40}
RESOLUTION=${RESOLUTION:-1024}
GUIDANCE_WEIGHT=${GUIDANCE_WEIGHT:-4.5}
BATCH=${BATCH:-8}
DECODE_BATCH=${DECODE_BATCH:-4}
METHOD_INDICES=${METHOD_INDICES:-"0 1 2 3"}   # subset of method indices to run
CHUNKS=${CHUNKS:?CHUNKS must list prompt-range boundaries}
TASK=${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}

read -r -a methods <<< "${METHOD_INDICES}"
NUM_METHODS=${#methods[@]}
METHOD_INDEX=${methods[TASK % NUM_METHODS]}
CHUNK_INDEX=$((TASK / NUM_METHODS))
read -r -a chunks <<< "${CHUNKS}"
START=${chunks[CHUNK_INDEX]}
STOP=${chunks[CHUNK_INDEX + 1]}
[[ -n "${START}" && -n "${STOP}" ]] || { echo "task ${TASK} has no range in CHUNKS='${CHUNKS}'" >&2; exit 2; }
METHOD_NAMES=(cfg cfg_cubic_z15 cfg_cubic_z2 cfg_cubic_z25)

[[ -s "${BASIS}" ]] || { echo "basis not found: ${BASIS}" >&2; exit 2; }
[[ -s "${COCO_PROMPTS}" ]] || { echo "prompts not found: ${COCO_PROMPTS}" >&2; exit 2; }

export HF_HOME=${HF_HOME:-/path/to/datasets/huggingface} HF_HUB_OFFLINE=1
export PYTHONPATH="${PROJECT_ROOT}:${EDM2_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
nvidia-smi -L || true
echo "generation: method ${METHOD_INDEX} (${METHOD_NAMES[METHOD_INDEX]}) range [${START}, ${STOP}) on ${HOSTNAME}, GPU ${CUDA_VISIBLE_DEVICES:-unknown}"

"${PYTHON}" -m sd35.generate "${METHOD_INDEX}" \
    --split coco \
    --prompts "${COCO_PROMPTS}" \
    --outroot "${OUTROOT}" \
    --basis "${BASIS}" \
    --model "${MODEL}" \
    --num_steps "${NUM_STEPS}" \
    --resolution "${RESOLUTION}" \
    --guidance_weight "${GUIDANCE_WEIGHT}" \
    --batch "${BATCH}" \
    --decode_batch "${DECODE_BATCH}" \
    --start "${START}" --stop "${STOP}" \
    --resume
echo "generation complete: method ${METHOD_INDEX} range [${START}, ${STOP})"
