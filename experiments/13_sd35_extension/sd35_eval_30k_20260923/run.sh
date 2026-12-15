#!/usr/bin/env bash
#SBATCH --job-name=sd35-30k
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --gres=gpu:bk:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-1
#SBATCH --output=/path/to/workspace/sd35_eval_30k_20260923/%A_%a.log
set -euo pipefail
ROOT=/path/to/workspace/sd35_eval_30k_20260923
export PYTHONPATH=/path/to/workspace/Linear_CFG:/path/to/workspace/Linear_CFG/edm2
export HF_HOME=/path/to/datasets/huggingface
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
METHODS=(cfg cfg_cubic_z15)
METHOD=${METHODS[$SLURM_ARRAY_TASK_ID]}
cd /path/to/workspace/Linear_CFG
/path/to/workspace/.venv/bin/python "$ROOT/evaluate_requested.py" "$METHOD"
/path/to/workspace/.venv-iqa/bin/python sd35/evaluate_hps_eca.py "$METHOD" --outroot "$ROOT" --prompts "$ROOT/_reference/prompts/coco30k.jsonl" --limit 30000 --batch 32 --workers 8
/path/to/workspace/.venv/bin/python - "$METHOD" "$ROOT" <<'PY'
import sys
from sd35 import evaluate_dino
method, root = sys.argv[1:]
evaluate_dino.METHODS = [s for s in evaluate_dino.METHODS if s['name'] == method]
sys.argv = ['evaluate_dino', '--outroot', root, '--limit', '30000']
evaluate_dino.main()
PY
