#!/usr/bin/env bash
# Smoke for the w=12.5 runs: 64 images per run into generated_sd15/smoke_w12p5 (cleared first).
#SBATCH --job-name=sd15-w12p5-smoke
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd15/output/%j_smoke_w12p5.txt
#SBATCH --partition=node2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 01:00:00
set -euo pipefail
PY=/path/to/workspace/.venv/bin/python
export PYTHONPATH="$PWD:$PWD/edm2" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
if nvidia-smi -L | grep -q GPU-581c68c4-a895-2d79-98e9-a3f26ef44b29; then echo "faulty GPU"; exit 1; fi
rm -rf /path/to/outputs/generated_sd15/smoke_w12p5
for RUN in $($PY -c "from sd15.generate_w12p5 import RUNS_W12P5 as R; print(*R)"); do
  $PY -m sd15.generate_w12p5 --run "$RUN" --limit 64 --subdir smoke_w12p5
  cat /path/to/outputs/generated_sd15/smoke_w12p5/$RUN/stats_shard0of1.json; echo
done
echo "smoke ok"
