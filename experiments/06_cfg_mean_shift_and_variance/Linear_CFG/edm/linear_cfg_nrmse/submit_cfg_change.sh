#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
mkdir -p results_cfg_change/logs

compute_job="$(sbatch --parsable run_cfg_change_compute.sbatch)"
aggregate_job="$(sbatch --parsable --dependency="afterok:${compute_job}" run_cfg_change_aggregate.sbatch)"

echo "compute=${compute_job}"
echo "aggregate=${aggregate_job}"
