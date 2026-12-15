#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation
PYTHON=/path/to/workspace/.venv/bin/python3
GPU_CONCURRENCY=9

mkdir -p "$ROOT/logs" "$ROOT/results"
CLASS_COUNT=$("$PYTHON" "$ROOT/generate.py" --list-classes | wc -l)
if [[ "$CLASS_COUNT" -ne 57 ]]; then
  echo "expected 57 classes; discovered $CLASS_COUNT" >&2
  exit 1
fi
LAST_INDEX=$((CLASS_COUNT - 1))
GENERATION_JOB=$(sbatch --parsable --array="0-${LAST_INDEX}%${GPU_CONCURRENCY}" "$ROOT/run_generate.sbatch")
ANALYSIS_JOB=$(sbatch --parsable --dependency="afterok:${GENERATION_JOB}" "$ROOT/run_analyze.sbatch")

"$PYTHON" -c "import json, pathlib, time; pathlib.Path('$ROOT/submission.json').write_text(json.dumps({'generation_job': '$GENERATION_JOB', 'analysis_job': '$ANALYSIS_JOB', 'class_count': $CLASS_COUNT, 'gpu_concurrency': $GPU_CONCURRENCY, 'submitted_at': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=2) + '\\n')"
echo "generation_job=$GENERATION_JOB"
echo "analysis_job=$ANALYSIS_JOB"
