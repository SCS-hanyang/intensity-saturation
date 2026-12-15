#!/bin/bash
#SBATCH --job-name=dit_xl2_all
#SBATCH --account=ms
#SBATCH --output=output/%A_all_res.txt
#SBATCH --error=output/%A_all_err.txt
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:bk:1
#SBATCH -t 720:00:00

set -euo pipefail
cd /path/to/workspace/Linear_CFG/dit-xl2
prep_job=$(sbatch --parsable run_prepare_50k.sh)
array_job=$(sbatch --parsable --dependency="afterok:${prep_job}" run_50k_array.sh)
echo "prepare job: ${prep_job}"
echo "50k array job: ${array_job} (starts after successful preparation)"
