#!/usr/bin/env bash
set -euo pipefail
cd /path/to/workspace/Linear_CFG/cfg_component_ablation_3models_20260925
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 XFORMERS_DISABLED=1
exec /path/to/workspace/.venv-iqa/bin/python -u pipeline.py "$@"
