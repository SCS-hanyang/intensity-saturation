#!/bin/bash
#SBATCH --job-name=edm-wide-modes
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --nodes=1
#SBATCH --ntasks=5
#SBATCH --tres-per-task=cpu:8,gres/gpu:l4:1
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/edm/linearity_analysis/slurm-wide-%j.out

set -euo pipefail

SCRIPT_DIR=/path/to/workspace/Linear_CFG/edm/linearity_analysis
PYTHON_BIN=/path/to/workspace/.venv/bin/python
CACHE_ROOT=${SCRIPT_DIR}/results/wide_mode_trajectories_top50_b128
OUTPUT_BASE=${SCRIPT_DIR}/results/wide_mode_validation

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl-wide-mode-${SLURM_JOB_ID}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${SCRIPT_DIR}"
"${PYTHON_BIN}" -m py_compile \
  run_trajectory_modes_shard.py \
  analyze_absolute_h_factorization.py

srun --kill-on-bad-exit=1 --label \
  --ntasks=5 --tres-bind=gres/gpu:single:1 \
  "${PYTHON_BIN}" -u run_trajectory_modes_shard.py \
  --results-root "${CACHE_ROOT}" \
  --n-samples 1024 \
  --seed-start 100000 \
  --top-k 50 \
  --batch-size 128 \
  --num-shards 5 \
  --shard-id-env SLURM_PROCID \
  --device cuda:0

"${PYTHON_BIN}" -u validate_wide_mode_cache.py \
  --reference-root "${SCRIPT_DIR}/results" \
  --wide-root "${CACHE_ROOT}" \
  --output "${OUTPUT_BASE}/cache_equivalence.json"

for MODE_COUNT in 10 30 50; do
  "${PYTHON_BIN}" -u analyze_absolute_h_factorization.py \
    --results-root "${CACHE_ROOT}" \
    --output-root "${OUTPUT_BASE}/top${MODE_COUNT}" \
    --max-modes "${MODE_COUNT}"
done

"${PYTHON_BIN}" -u compare_wide_mode_validation.py \
  --root "${OUTPUT_BASE}"

echo "Completed top-10/top-30/top-50 mode-held-out validation."
echo "Results: ${OUTPUT_BASE}"
