#!/bin/bash
set -euo pipefail

SCRIPT_DIR=/path/to/workspace/Linear_CFG/edm/linearity_analysis
cd "${SCRIPT_DIR}"
sbatch run_denoiser_linearity_3gpu.sh
