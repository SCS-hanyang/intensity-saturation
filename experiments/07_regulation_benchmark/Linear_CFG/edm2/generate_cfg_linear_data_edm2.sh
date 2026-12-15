#!/bin/bash

#SBATCH --job-name=gen_edm2
#SBATCH --account=ms
#SBATCH --output=output/%A_res.txt
#SBATCH --error=output/%A_err.txt
#SBATCH --partition=node2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1

#SBATCH -t 720:00:00

hostname

cd /path/to/workspace/Linear_CFG/edm2

uv run generate_cfg_linear_data_edm2.py \
    --classes 0 31 64 430 483 933 \
    --cond_pkl   pretrained/edm2-img512-s-2147483-0.070.pkl \
    --uncond_pkl pretrained/edm2-img512-s-uncond-2147483-0.070.pkl \
    --weights 1 1.4 2 2.5 3 5 8 12 \
    --modes cfg \
    --n_samples 1000  \
    --outdir ./Covariance_ImageNetGenerated \
    --sigma_low 8.28 --num_steps 32 --batch_size 64 --store_dtype float16
exit 0