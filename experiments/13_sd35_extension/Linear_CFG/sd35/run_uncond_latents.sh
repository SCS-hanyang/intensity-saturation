#!/usr/bin/env bash
# Slurm array worker: generate one range of unconditional SD-3.5-medium latents.
# BOUNDS is a space-separated list of shard-aligned indices; task i handles
# [BOUNDS[i], BOUNDS[i+1]).  SKIP_MARKER (optional) makes the task a no-op when
# the initial convergence stage already passed.

#SBATCH --job-name=sd35-uncond
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd35/output/%A_%a_uncond_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd35/output/%A_%a_uncond_err.txt
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:bk:1
#SBATCH -t 48:00:00

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/path/to/workspace/Linear_CFG}
EDM2_REPO=${EDM2_REPO:-${PROJECT_ROOT}/edm2}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd35}
SHARD_DIR=${SHARD_DIR:-${OUTROOT}/_reference/uncond_latents}
STATS_DIR=${STATS_DIR:-${OUTROOT}/_reference/uncond_stats}
MODEL=${MODEL:-stabilityai/stable-diffusion-3.5-medium}
NUM_STEPS=${NUM_STEPS:-40}
RESOLUTION=${RESOLUTION:-1024}
BATCH=${BATCH:-8}
BOUNDS=${BOUNDS:?BOUNDS must list shard-aligned range boundaries}
SKIP_MARKER=${SKIP_MARKER:-}
TASK=${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}

read -r -a bounds <<< "${BOUNDS}"
START=${bounds[TASK]}
STOP=${bounds[TASK + 1]}
[[ -n "${START}" && -n "${STOP}" ]] || { echo "task ${TASK} has no range in BOUNDS='${BOUNDS}'" >&2; exit 2; }

export HF_HOME=${HF_HOME:-/path/to/datasets/huggingface} HF_HUB_OFFLINE=1
export PYTHONPATH="${PROJECT_ROOT}:${EDM2_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
nvidia-smi -L || true
echo "unconditional latents [${START}, ${STOP}) on ${HOSTNAME}, GPU ${CUDA_VISIBLE_DEVICES:-unknown}"

SKIP_ARGS=()
if [[ -n "${SKIP_MARKER}" ]]; then
    SKIP_ARGS=(--skip_if_marker "${SKIP_MARKER}")
fi
"${PYTHON}" -m sd35.prepare_uncond_latents \
    --shard_dir "${SHARD_DIR}" \
    --start "${START}" --stop "${STOP}" \
    --batch "${BATCH}" \
    --model "${MODEL}" \
    --num_steps "${NUM_STEPS}" \
    --resolution "${RESOLUTION}" \
    "${SKIP_ARGS[@]}"
echo "done [${START}, ${STOP})"
