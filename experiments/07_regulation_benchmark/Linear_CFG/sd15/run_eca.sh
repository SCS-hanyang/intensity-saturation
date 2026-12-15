#!/usr/bin/env bash
# CPU-only ECA@10 for one run on node2 (images live on node2 local disk; no GPU requested,
# low CPU/IO priority so the running generation jobs are not disturbed). RUN=<run> sbatch run_eca.sh
#SBATCH --job-name=sd15-eca
#SBATCH --account=ms
#SBATCH --partition=node2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --nice=100
#SBATCH -t 03:00:00
#SBATCH --output=/path/to/workspace/Linear_CFG/sd15/output/%j_eca_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd15/output/%j_eca_err.txt
set -euo pipefail
export PYTHONUNBUFFERED=1
RUN=${RUN:?RUN is required}
D=/path/to/workspace/Linear_CFG
cd "$D"
nice -n 19 ionice -c 3 /path/to/workspace/.venv/bin/python \
  -m sd15.evaluate_eca "$RUN" --workers 4 --copy_to "$D/sd15/output/eca" ${EXTRA:-}
