#!/bin/bash
set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/equation_accuracy
mkdir -p "$ROOT/logs"

COMPUTE_JOB=$(sbatch --parsable "$ROOT/effect_compute.sh")
AGGREGATE_JOB=$(sbatch --parsable --dependency="afterok:${COMPUTE_JOB}" "$ROOT/effect_aggregate.sh")

echo "compute_job=${COMPUTE_JOB}"
echo "aggregate_job=${AGGREGATE_JOB}"
