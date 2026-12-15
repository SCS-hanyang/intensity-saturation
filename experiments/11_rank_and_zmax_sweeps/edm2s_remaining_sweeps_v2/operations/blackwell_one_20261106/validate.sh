#!/bin/bash
set -euo pipefail
ROOT=/path/to/Intensity_Saturation/major/11_rank_and_zmax_sweeps/source/edm2s_remaining_sweeps_v2
hostname
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv
ls -ld "$ROOT" /path/to/outputs /path/to/outputs/edm2s_remaining_rank_zmax_20k_v2
test -f /path/to/outputs/edm2s_remaining_rank_zmax_20k_v2/interval/interval_only/batches/00000.json
for SHARD in 0 1 2 3; do
  SLURM_ARRAY_TASK_ID=$SHARD bash "$ROOT/run.sh" transfer blackwell
done
