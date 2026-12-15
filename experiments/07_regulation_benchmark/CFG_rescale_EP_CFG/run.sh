#!/bin/bash
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --nodelist=node1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:bk:1
#SBATCH --time=08:00:00
set -euo pipefail
TASK_ROOT=/path/to/Intensity_Saturation/07_regulation_benchmark/source/Linear_CFG/CFG_rescale_EP_CFG
TASK_WORK=/path/to/workspace
TASK_PY="$TASK_WORK/.venv/bin/python"
TASK_IQA="$TASK_WORK/.venv-iqa/bin/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$TASK_WORK/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$TASK_ROOT/.mplcache"
cd "$TASK_ROOT"
MODE=${1:?pilot, generate, or evaluate}
INDEX=${SLURM_ARRAY_TASK_ID:?array required}
echo "mode=$MODE index=$INDEX job=$SLURM_JOB_ID host=$(hostname)"
trap 'echo "FAILED mode=$MODE index=$INDEX line=$LINENO" >&2' ERR
nvidia-smi --query-gpu=name,memory.total --format=csv
if [[ $MODE == generate ]]; then
    "$TASK_PY" test_guidance.py
    "$TASK_PY" generate.py --stage full --task "$((INDEX / 3))" --shard "$((INDEX % 3))"
    exit 0
fi
if [[ $MODE == pilot ]]; then
    STAGE=pilot
else
    STAGE=full
fi
TASK_RUN=$($TASK_PY -c 'import experiment as c,sys; print(c.run_dir(sys.argv[1],c.tasks(sys.argv[1])[int(sys.argv[2])]))' "$STAGE" "$INDEX")
if [[ $MODE == pilot ]]; then
    "$TASK_PY" test_guidance.py
    "$TASK_PY" generate.py --stage pilot --task "$INDEX" --smoke
    "$TASK_IQA" evaluate_quality.py --run "$TASK_RUN" --stage pilot --limit 64
    "$TASK_PY" evaluate_dino_eca.py --run "$TASK_RUN" --stage pilot --out "$TASK_ROOT/pilot/smoke" --limit 64 --workers 4
    "$TASK_PY" generate.py --stage pilot --task "$INDEX"
fi
"$TASK_PY" results.py validate --stage "$STAGE" --task "$INDEX"
"$TASK_IQA" evaluate_quality.py --run "$TASK_RUN" --stage "$STAGE"
"$TASK_PY" evaluate_dino_eca.py --run "$TASK_RUN" --stage "$STAGE" --out "$TASK_ROOT/$STAGE/results" --workers 4
