#!/usr/bin/env bash
# Slurm array worker (w=12.5): task k -> run RUNS_W12P5[k // SHARDS], shard k % SHARDS (one L40S each).
#SBATCH --job-name=sd15-w12p5
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd15/output/%A_%a_gen_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd15/output/%A_%a_gen_err.txt
#SBATCH --partition=node2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 48:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
PY=/path/to/workspace/.venv/bin/python
SHARDS=${SHARDS:-2}
export PYTHONPATH="$PWD:$PWD/edm2" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TASK=${SLURM_ARRAY_TASK_ID:?}
RUN=$($PY -c "from sd15.generate_w12p5 import RUNS_W12P5 as R; print(R[${TASK} // ${SHARDS}])")
SHARD=$(( TASK % SHARDS ))
nvidia-smi -L || true
# node2 L40S with uncorrectable ECC errors since 2026-12-09 22:40: never compute on it.
# Give it back after a minute and requeue this task so another L40S is used.
BAD_GPU=GPU-581c68c4-a895-2d79-98e9-a3f26ef44b29
if nvidia-smi -L | grep -q "${BAD_GPU}"; then
  echo "$(date) assigned faulty GPU ${BAD_GPU}; requeueing ${SLURM_ARRAY_JOB_ID}_${TASK}"
  sleep 60
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${TASK}"
  exit 0
fi
echo "${RUN} shard ${SHARD}/${SHARDS} on ${HOSTNAME}"
$PY -m sd15.generate_w12p5 --run "${RUN}" --shard "${SHARD}" --shards "${SHARDS}" --batch 32
echo "done ${RUN} shard ${SHARD}"
