#!/bin/bash
#SBATCH --job-name=xxl_cfg_sweep
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:bk:1
#SBATCH --time=24:00:00
set -euo pipefail
TASK_ROOT=/path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/xxl_cfg_sweep
TASK_PY=/path/to/workspace/.venv/bin/python3
TASK_IQA=/path/to/workspace/.venv-iqa/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/user-xxl-cfg-sweep-matplotlib
cd /path/to/workspace/Linear_CFG/edm2
TASK_ID=${SLURM_ARRAY_TASK_ID:?}
echo "host=$(hostname) job=$SLURM_JOB_ID task=$TASK_ID mode=${1:-full}"
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "${1:-full}" = smoke ]; then
    "$TASK_PY" "$TASK_ROOT/check_protocol.py"
    "$TASK_PY" "$TASK_ROOT/generate.py" --task "$TASK_ID" --limit 64
    "$TASK_PY" "$TASK_ROOT/evaluate.py" --task "$TASK_ID" --smoke
    "$TASK_IQA" "$TASK_ROOT/hps.py" --task "$TASK_ID" --smoke
else
    "$TASK_PY" "$TASK_ROOT/check_protocol.py"
    "$TASK_PY" "$TASK_ROOT/generate.py" --task "$TASK_ID"
    "$TASK_PY" "$TASK_ROOT/evaluate.py" --task "$TASK_ID"
    "$TASK_IQA" "$TASK_ROOT/hps.py" --task "$TASK_ID"
fi
