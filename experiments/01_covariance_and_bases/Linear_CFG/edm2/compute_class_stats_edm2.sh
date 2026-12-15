#!/bin/bash

#SBATCH --job-name=cov_cls
#SBATCH --account=ms
#SBATCH --output=output/%A_res.txt
#SBATCH --error=output/%A_err.txt
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:bk:1

#SBATCH -t 720:00:00

hostname

cd /path/to/workspace/Linear_CFG/edm2

CLASS_IDX=(0 31 64 430 483 817 933)

uv run compute_class_stats_edm2.py      \
        --out-root /path/to/outputs/Covariance_ImageNet_Latent   \
        --network pretrained/edm2-img512-s-2147483-0.070.pkl \
        --classes "${CLASS_IDX[@]}" \
        --num-images 50000 \
        --num-classes 7 \
        --batch 512 \
        --no-fp16 --tf32
exit 0
 