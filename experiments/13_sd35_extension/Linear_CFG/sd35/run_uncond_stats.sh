#!/usr/bin/env bash
# Convergence check + mean/covariance/basis from the unconditional latent shards.
# STAGE=initial (10k decision) or STAGE=final (20k decision, saves regardless).
# Runs on the main server where /models is a local disk.

#SBATCH --job-name=sd35-stats
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd35/output/%A_stats_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd35/output/%A_stats_err.txt
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 24:00:00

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
INITIAL_NUM=${INITIAL_NUM:-10000}
MAX_NUM=${MAX_NUM:-20000}
STAGE=${STAGE:?STAGE must be initial or final}

export PYTHONPATH="${PROJECT_ROOT}:${EDM2_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
echo "stats stage ${STAGE} on ${HOSTNAME}, GPU ${CUDA_VISIBLE_DEVICES:-unknown}"

"${PYTHON}" -m sd35.prepare_uncond_stats \
    --shard_dir "${SHARD_DIR}" \
    --outdir "${STATS_DIR}" \
    --stage "${STAGE}" \
    --model "${MODEL}" \
    --num_steps "${NUM_STEPS}" \
    --resolution "${RESOLUTION}" \
    --initial_num "${INITIAL_NUM}" \
    --max_num "${MAX_NUM}" \
    --comparison_num 5000 \
    --probe_size 512 \
    --rank 6 \
    --top_k 5 \
    --oversample 8 \
    --power_iters 2 \
    --z_max_list 1.5,2,2.5 \
    --max_principal_angle_deg 5 \
    --max_projector_distance 0.05 \
    --max_eigenvalue_rel_change 0.05 \
    --min_relative_eigengap 0.02 \
    --max_gain_mean_abs_diff 0.02 \
    --max_damped_output_rel_rmse 0.01
echo "stats stage ${STAGE} complete"
