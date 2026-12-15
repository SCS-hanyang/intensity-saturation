#!/bin/bash
# One-time setup for the 50k metric comparison. Run this before run_50k_array.sh.
#
#   sbatch run_prepare_50k.sh
#
# Two steps, neither of which should be repeated per method:
#   1. cache the top-5 uncond PC basis, so generation processes do not each
#      load the 2 GiB covariance SVD
#   2. build the class-balanced real InceptionV3 feature bank that Precision and
#      Recall need, and warm the dnnlib cache for the Inception pickle so the
#      concurrent evaluation processes do not race on the download

#SBATCH --job-name=prep50k
#SBATCH --account=ms
#SBATCH --output=output/%A_prep_res.txt
#SBATCH --error=output/%A_prep_err.txt
#SBATCH --partition=main
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH -t 48:00:00

set -euo pipefail
hostname
cd /path/to/workspace/Linear_CFG/edm2

OUTROOT=/path/to/outputs/generated_50k
SHRINK_PCS=0-4
NUM_CLASSES=1000
PER_CLASS=50
if [ "$((NUM_CLASSES * PER_CLASS))" -ne 50000 ]; then
    echo "invalid class layout: ${NUM_CLASSES} classes x ${PER_CLASS} per class" >&2
    exit 2
fi

mkdir -p "${OUTROOT}"

echo "=== step 1: uncond PC basis (${SHRINK_PCS}) ==="
uv run precompute_uncond_basis.py \
    --cov_dir edm2-img512-s-uncond \
    --shrink_pcs "${SHRINK_PCS}" \
    --out "edm2-img512-s-uncond/basis_${SHRINK_PCS}.pt"

echo "=== step 2: real reference features (50 per class, 1000 classes) ==="
# 64 cores on this node and /path/to/datasets is a local NVMe, so the JPEG decode and
# resize is the only bottleneck; 32 workers keeps the GPU fed.
uv run prepare_real_reference.py \
    --imagenet_root /path/to/datasets/imagenet/ILSVRC/Data/CLS-LOC/train \
    --num_classes "${NUM_CLASSES}" \
    --per_class "${PER_CLASS}" \
    --resolution 512 \
    --out "${OUTROOT}/_reference/real_inception_50k.pt" \
    --batch 64 \
    --workers 32

echo "prepare complete"
exit 0
