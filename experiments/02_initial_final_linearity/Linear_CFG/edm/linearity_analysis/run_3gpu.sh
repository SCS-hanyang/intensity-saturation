#!/bin/bash
#SBATCH --job-name=edm-linearity
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --tres-per-task=cpu:8,gres/gpu:bk:1
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/linearity_analysis/slurm-%j.out

set -euo pipefail

SCRIPT_DIR=/path/to/workspace/Linear_CFG/edm/linearity_analysis
PYTHON_BIN=/path/to/workspace/.venv/bin/python
RESULTS_ROOT=${RESULTS_ROOT:-${SCRIPT_DIR}/results}
N_SAMPLES=${N_SAMPLES:-1024}
SEED_START=${SEED_START:-100000}
TOP_K=${TOP_K:-10}
BATCH_SIZE=${BATCH_SIZE:-64}
BOOTSTRAP=${BOOTSTRAP:-2000}
SAVE_FINAL_IMAGES=${SAVE_FINAL_IMAGES:-1}

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PYTHONUNBUFFERED=1

cd "${SCRIPT_DIR}"
"${PYTHON_BIN}" selftest.py

FINAL_IMAGE_ARGS=(--save-final-images)
if [[ "${SAVE_FINAL_IMAGES}" == "0" ]]; then
    FINAL_IMAGE_ARGS=(--no-save-final-images)
fi

srun --kill-on-bad-exit=1 --label \
    --ntasks=3 --tres-bind=gres/gpu:single:1 \
    "${PYTHON_BIN}" -u run_shard.py \
    --results-root "${RESULTS_ROOT}" \
    --n-samples "${N_SAMPLES}" \
    --seed-start "${SEED_START}" \
    --top-k "${TOP_K}" \
    --batch-size "${BATCH_SIZE}" \
    --num-shards 3 \
    --shard-id-env SLURM_PROCID \
    --device cuda:0 \
    "${FINAL_IMAGE_ARGS[@]}"

"${PYTHON_BIN}" -u aggregate.py \
    --results-root "${RESULTS_ROOT}" \
    --bootstrap "${BOOTSTRAP}"

echo "Completed fixed and dynamic Gaussian linearity analysis."
echo "Results: ${RESULTS_ROOT}"

