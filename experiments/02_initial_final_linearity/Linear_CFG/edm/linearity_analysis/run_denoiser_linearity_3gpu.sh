#!/bin/bash
#SBATCH --job-name=denoiser-linearity
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --tres-per-task=cpu:8,gres/gpu:bk:1
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/linearity_analysis/denoiser-linearity-%j.out

set -euo pipefail

SCRIPT_DIR=/path/to/workspace/Linear_CFG/edm/linearity_analysis
PYTHON_BIN=/path/to/workspace/.venv/bin/python
RESULTS_ROOT=${RESULTS_ROOT:-${SCRIPT_DIR}/results}
N_PAIRS=${N_PAIRS:-512}
SEED_START=${SEED_START:-100000}
TOP_K=${TOP_K:-10}
PAIR_BATCH_SIZE=${PAIR_BATCH_SIZE:-32}
BOOTSTRAP=${BOOTSTRAP:-2000}
VERIFY_EXISTING=${VERIFY_EXISTING:-1}

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PYTHONUNBUFFERED=1

cd "${SCRIPT_DIR}"
"${PYTHON_BIN}" denoiser_linearity_common.py

VERIFY_ARGS=(--verify-existing)
if [[ "${VERIFY_EXISTING}" == "0" ]]; then
    VERIFY_ARGS=(--no-verify-existing)
fi

srun --kill-on-bad-exit=1 --label \
    --ntasks=3 --tres-bind=gres/gpu:single:1 \
    "${PYTHON_BIN}" -u run_denoiser_linearity_shard.py \
    --results-root "${RESULTS_ROOT}" \
    --n-pairs "${N_PAIRS}" \
    --seed-start "${SEED_START}" \
    --top-k "${TOP_K}" \
    --pair-batch-size "${PAIR_BATCH_SIZE}" \
    --num-shards 3 \
    --shard-id-env SLURM_PROCID \
    --device cuda:0 \
    "${VERIFY_ARGS[@]}"

"${PYTHON_BIN}" -u aggregate_denoiser_linearity.py \
    --results-root "${RESULTS_ROOT}" \
    --bootstrap "${BOOTSTRAP}"

"${PYTHON_BIN}" -u visualize_denoiser_linearity.py \
    --results-root "${RESULTS_ROOT}"

echo "Completed top-10 denoiser-linearity analysis."
echo "Results: ${RESULTS_ROOT}/denoiser_linearity"
