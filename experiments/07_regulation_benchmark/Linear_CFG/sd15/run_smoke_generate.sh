#!/usr/bin/env bash
# Smoke test: stock-pipeline check, then 32 images for each of the 14 runs into smoke/.
#SBATCH --job-name=sd15-gen-smoke
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd15/output/%j_gen_smoke_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd15/output/%j_gen_smoke_err.txt
#SBATCH --partition=node2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH -t 03:00:00
set -euo pipefail
PY=/path/to/workspace/.venv/bin/python
export PYTHONPATH="$PWD:$PWD/edm2" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASIS=${BASIS:-/path/to/outputs/generated_sd15/_reference/uncond_stats/basis_0-4.pt}
rm -rf /path/to/outputs/generated_sd15/smoke  # stale configs from earlier code would block resume
$PY -m sd15.smoke_test_generate
for run in cfg apg cfgpp interval fdg rescale epcfg; do for v in base ours; do
  start=$(date +%s)
  $PY -m sd15.generate --run ${run}__${v} --subdir smoke --limit 32 --batch 32 --basis "$BASIS" --expect_basis_samples 40000
  echo "TIME ${run}__${v} $(( $(date +%s) - start )) s"
done; done
du -sb /path/to/outputs/generated_sd15/smoke/*/images | sort -k2
find /path/to/outputs/generated_sd15/smoke -name "*.png" | wc -l
