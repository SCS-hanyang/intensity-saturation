#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
mkdir -p results/cfg_ris_mask_prediction/logs

compute_job="$(sbatch --parsable run_cfg_ris_compute.sbatch)"
aggregate_job="$(sbatch --parsable --dependency="afterok:${compute_job}" run_cfg_ris_aggregate.sbatch)"

echo "CFG RIS-mask compute array: ${compute_job}"
echo "CFG RIS-mask aggregate/figures: ${aggregate_job}"
