#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
mkdir -p results/ris_mask_prediction/logs

compute_job="$(sbatch --parsable run_ris_mask_compute.sbatch)"
aggregate_job="$(sbatch --parsable --dependency="afterok:${compute_job}" run_ris_mask_aggregate.sbatch)"

echo "RIS-mask compute array: ${compute_job}"
echo "RIS-mask aggregate/figures: ${aggregate_job}"

