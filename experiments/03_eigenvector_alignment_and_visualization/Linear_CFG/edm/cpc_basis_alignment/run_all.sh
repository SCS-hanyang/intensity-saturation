#!/usr/bin/env bash
set -euo pipefail

CPC_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPC_WORKSPACE="$(cd "${CPC_SCRIPT_DIR}/../../.." && pwd)"
CPC_GPU="${CPC_GPU:-4}"
CPC_STATS_ROOT="${CPC_STATS_ROOT:-/path/to/outputs/Covariance_ImageNetGenerated}"
CPC_RESULTS_DIR="${CPC_RESULTS_DIR:-${CPC_SCRIPT_DIR}/results}"

cd "${CPC_WORKSPACE}"
CUDA_VISIBLE_DEVICES="${CPC_GPU}" uv run python "${CPC_SCRIPT_DIR}/selftest.py"
CUDA_VISIBLE_DEVICES="${CPC_GPU}" uv run python "${CPC_SCRIPT_DIR}/analyze.py" \
  --stats-root "${CPC_STATS_ROOT}" \
  --output-dir "${CPC_RESULTS_DIR}" \
  --device cuda:0 \
  "$@"

