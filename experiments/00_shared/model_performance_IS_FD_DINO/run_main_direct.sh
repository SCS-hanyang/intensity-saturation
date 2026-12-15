#!/bin/bash
# Main server: slurm has all CPUs allocated, so run directly on the idle GPU 8, two jobs at a time.
HERE=/path/to/workspace/model_performance_IS_FD_DINO
cd /path/to/workspace; unset VIRTUAL_ENV
run_one() {
  read -r SERVER ROOT METHOD <<< "$1"
  DATASET=$(basename "$ROOT"); TAG="${SERVER}__${DATASET}__${METHOD}"
  CUDA_VISIBLE_DEVICES=8 uv run python "$HERE/evaluate_fd_dino_is.py" \
    --images "$ROOT/$METHOD" --tag "$TAG" --server "$SERVER" --dataset "$DATASET" --method "$METHOD" \
    --output-dir "$HERE" --batch 64 --workers 6 > "$HERE/logs/main_${TAG}.log" 2>&1
  echo "done $TAG rc=$?"
}
mapfile -t JOBS < "$HERE/jobs_main.txt"
for ((i=0; i<${#JOBS[@]}; i+=2)); do
  run_one "${JOBS[i]}" &
  [ -n "${JOBS[i+1]:-}" ] && run_one "${JOBS[i+1]}" &
  wait
done
echo ALL_MAIN_DONE
