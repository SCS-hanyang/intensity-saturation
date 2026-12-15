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


uv run visualize_cpcs_edm2.py \
  --stats_dir /path/to/outputs/Covariance_ImageNet_Latent \
  --out_dir ./Covariance_ImageNetGenerated --class_idx 0 \
  --net_pkl pretrained/edm2-img512-s-2147483-0.070.pkl \
  --n_show 25 --scale_mode classvar --k 3.0 --save_endpoints
exit 0
 