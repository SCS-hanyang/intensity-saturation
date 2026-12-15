#!/usr/bin/env bash
set -euo pipefail
# Run from the submission directory. Set CUDA_VISIBLE_DEVICES externally.
assets_config="${1:-configs/assets.json}"
output_dir="${2:-outputs}"
generation_python="${GEN_PYTHON:-.venv-gen/bin/python}"
evaluation_python="${EVAL_PYTHON:-.venv-eval/bin/python}"
"$generation_python" -m regbench.generate --case all --assets "$assets_config" --output "$output_dir" --batch 4
while IFS= read -r case_id; do
  "$evaluation_python" -m regbench.evaluate --run "$output_dir/paper-50k/$case_id" --assets "$assets_config"
done < <("$generation_python" -c 'from regbench.config import cases; print("\n".join(c["id"] for c in cases()))')
"$evaluation_python" -m regbench.table --results-root "$output_dir/paper-50k" --output "$output_dir/table.tex"
