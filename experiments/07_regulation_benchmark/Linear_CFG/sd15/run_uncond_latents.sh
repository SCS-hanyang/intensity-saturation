#!/usr/bin/env bash
# Slurm array worker: unconditional SD-1.5 latents for [BOUNDS[i], BOUNDS[i+1]) on one A100.
#SBATCH --job-name=sd15-uncond
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd15/output/%A_%a_uncond_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd15/output/%A_%a_uncond_err.txt
#SBATCH --partition=node2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH -t 48:00:00
set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/path/to/workspace/Linear_CFG}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd15}
SHARD_DIR=${SHARD_DIR:-${OUTROOT}/_reference/uncond_latents}
BATCH=${BATCH:-64}
BOUNDS=${BOUNDS:?BOUNDS must list range boundaries}
SKIP_MARKER=${SKIP_MARKER:-}
TASK=${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}
read -r -a bounds <<< "${BOUNDS}"
START=${bounds[TASK]}; STOP=${bounds[TASK + 1]}
export HF_HOME=${HF_HOME:-/path/to/datasets/huggingface} HF_HUB_OFFLINE=1
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/edm2${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
nvidia-smi -L || true
echo "unconditional latents [${START}, ${STOP}) on ${HOSTNAME}, GPU ${CUDA_VISIBLE_DEVICES:-?}"
SKIP_ARGS=(); [[ -n "${SKIP_MARKER}" ]] && SKIP_ARGS=(--skip_if_marker "${SKIP_MARKER}")
"${PYTHON}" -m sd15.prepare_uncond_latents --shard_dir "${SHARD_DIR}" \
    --start "${START}" --stop "${STOP}" --batch "${BATCH}" "${SKIP_ARGS[@]}"
echo "done [${START}, ${STOP})"
