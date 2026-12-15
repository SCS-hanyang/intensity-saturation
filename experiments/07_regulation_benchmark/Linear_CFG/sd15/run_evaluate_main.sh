#!/usr/bin/env bash
# Table-2 metrics on the main server (A40) from the copy in main:/path/to/outputs/generated_sd15.
# task k -> EVAL_RUNS[k]. cuDNN off: the system cuDNN in /lib clashes with the venv's
# (CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH); xFormers off: venv build is for torch 2.10.
# Table-2 ECA = evaluate.py (all channels >=249 or all <=6); HPSv2.1 = evaluate_hps_eca.py.
#SBATCH --job-name=sd15-eval
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd15/output/%A_%a_eval_main.txt
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 06:00:00
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/edm2" PYTHONUNBUFFERED=1 HF_HOME=/path/to/datasets/huggingface HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1 NO_CUDNN=1
EVAL_RUNS=(cfg_w12p5__base cfg_w12p5__ours apg_w12p5__base apg_w12p5__ours cfgpp_l1p0__base cfgpp_l1p0__ours interval_w12p5__base interval_w12p5__ours)
RUN=${EVAL_RUNS[${SLURM_ARRAY_TASK_ID:?}]}
OUT=$PWD/sd15/output/metrics
nvidia-smi -L; echo "== $RUN"
/path/to/workspace/.venv/bin/python -m sd15.evaluate "$RUN" --copy_to "$OUT" --no_cudnn
/path/to/workspace/.venv-iqa/bin/python sd15/evaluate_hps_eca.py "$RUN" --copy_to "$OUT" --batch 64
echo "done $RUN"
