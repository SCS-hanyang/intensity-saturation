#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
mkdir -p results/logs

compute_job="$(sbatch --parsable run_compute.sbatch)"
aggregate_job="$(sbatch --parsable --dependency="afterok:${compute_job}" run_aggregate.sbatch)"

echo "compute array: ${compute_job}"
echo "aggregate and figures: ${aggregate_job}"

