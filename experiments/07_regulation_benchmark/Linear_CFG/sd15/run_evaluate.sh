#!/usr/bin/env bash
# Table-2 metrics for one run on node2 (images stay on node2's disk): task k -> EVAL_RUNS[k].
#   evaluate.py (.venv): P/R + FID (Inception), FD_DINOv2, HSV saturation, contrast, ECA@10
#   evaluate_hps_eca.py (.venv-iqa): HPSv2.1 (paired caption)
# LIMIT=<n> for a smoke test (writes *_n<n> files).
#SBATCH --job-name=sd15-eval
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd15/output/%A_%a_eval.txt
#SBATCH --partition=node2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -t 08:00:00
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/edm2" PYTHONUNBUFFERED=1 HF_HOME=/path/to/datasets/huggingface HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1
EVAL_RUNS=(cfg_w12p5__base cfg_w12p5__ours apg_w12p5__base apg_w12p5__ours cfgpp_l1p0__base cfgpp_l1p0__ours interval_w12p5__base interval_w12p5__ours)
RUN=${EVAL_RUNS[${SLURM_ARRAY_TASK_ID:?}]}
LIM=${LIMIT:+--limit $LIMIT}
OUT=$PWD/sd15/output/metrics
nvidia-smi -L
# node2 L40S with uncorrectable ECC errors (see run_generate.sh): requeue instead of computing on it.
BAD_GPU=GPU-581c68c4-a895-2d79-98e9-a3f26ef44b29
if nvidia-smi -L | grep -q "${BAD_GPU}"; then
  echo "$(date) assigned faulty GPU; requeueing ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  sleep 60; scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; exit 0
fi
echo "== $RUN"
/path/to/workspace/.venv/bin/python -m sd15.evaluate "$RUN" --copy_to "$OUT" $LIM
/path/to/workspace/.venv-iqa/bin/python sd15/evaluate_hps_eca.py "$RUN" --copy_to "$OUT" --batch 64 $LIM
echo "done $RUN"
