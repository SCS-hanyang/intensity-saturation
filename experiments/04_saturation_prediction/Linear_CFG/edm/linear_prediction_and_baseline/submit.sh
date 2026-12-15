#!/bin/bash
# Submit the full 50-class computation + aggregation as one GPU job.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p results/logs
sbatch run_compute.sbatch
