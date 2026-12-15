#!/bin/bash

#SBATCH --job-name=bg
#SBATCH --account=ms
#SBATCH --output=output/%A_res.txt
#SBATCH --error=output/%A_err.txt
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:bk:1

#SBATCH -t 720:00:00

hostname

cd /path/to/workspace/Linear_CFG/edm2

#504 0,3,5,7,9,11,13,14,16,17,20,24,26,29,30,31
#207 1,2,6,9,11,12,18,21,24,26,27
#817 5,7,8,10,18
#947 1,5,8,9,11,21,28,31

gamma=2.0

for class_idx in 0 31 64 504 933; do
  XFORMERS_DISABLED=1 uv run analyze_black_bg_real_edm2.py \
    --classes ${class_idx} --gamma ${gamma} --cfg_weight ${gamma} --n_pcs_plot 5 --decode \
    --cov_root /path/to/outputs/Covariance_ImageNet_Latent \
    --shrink_pcs '0-0' --ks 1.5 2.0 3.0 5.0 8.0 15.0 --n_show 40 \
    --detect both --dark_thresh 0.3 --white_thresh 0.6 --dark_mode max --tau 0.3 \
    --outdir ./erase_bg    \
    --cfg_data_dir ./Covariance_ImageNetGenerated \
    --edm2_repo pretrained/edm2-img512-s-2147483-0.070.pkl
  done
exit 0