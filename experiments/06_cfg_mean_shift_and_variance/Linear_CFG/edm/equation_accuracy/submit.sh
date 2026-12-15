#!/bin/bash
set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/equation_accuracy
mkdir -p "$ROOT/logs"

compute_job=$(sbatch --parsable "$ROOT/compute.sh")
aggregate_job=$(sbatch --parsable --dependency="afterok:${compute_job}" "$ROOT/aggregate.sh")

echo "compute_job=${compute_job}"
echo "aggregate_job=${aggregate_job}"

