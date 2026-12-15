#!/bin/bash
#SBATCH --job-name=fdg50k
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:bk:1
#SBATCH --time=12:00:00
set -euo pipefail
TASK_ROOT=/path/to/Intensity_Saturation/07_regulation_benchmark/source/Linear_CFG/FDG
TASK_WORK=/path/to/workspace
TASK_PY="$TASK_WORK/.venv/bin/python"
TASK_IQA="$TASK_WORK/.venv-iqa/bin/python"
TASK_ID=${1:?setting index required}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$TASK_WORK/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$TASK_ROOT/.mplcache"
cd "$TASK_ROOT"
TASK_RUN=$($TASK_PY -c 'import fdg_common as c,sys; print(c.OUT/c.tasks()[int(sys.argv[1])]["run"])' "$TASK_ID")
echo "host=$(hostname) job=$SLURM_JOB_ID task=$TASK_ID run=$TASK_RUN"
nvidia-smi --query-gpu=name,memory.total --format=csv
trap 'echo "FAILED job=$SLURM_JOB_ID task=$TASK_ID line=$LINENO" >&2' ERR
"$TASK_PY" test_fdg.py
# First 64 images use the production seeds and batch size. Full run resumes them.
"$TASK_PY" generate.py --task "$TASK_ID" --limit 64
"$TASK_IQA" evaluate_quality.py --run "$TASK_RUN" --limit 64
"$TASK_PY" evaluate_dino_eca.py --run "$TASK_RUN" --out "$TASK_ROOT/smoke" --limit 64 --workers 4
"$TASK_PY" generate.py --task "$TASK_ID"
"$TASK_IQA" evaluate_quality.py --run "$TASK_RUN"
"$TASK_PY" evaluate_dino_eca.py --run "$TASK_RUN" --out "$TASK_ROOT/results" --workers 4
"$TASK_PY" report.py --task "$TASK_ID"
