#!/usr/bin/env bash
set -euo pipefail
cd /path/to/workspace/Linear_CFG/cfgpp_lambda_stage2
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 XFORMERS_DISABLED=1
export MPLCONFIGDIR="$PWD/.mplcache"
ACTION=$1
MODEL=$2
STAGE=${3:-8k}
ROOT=${4:-/path/to/outputs}
NAMES=(cfgpp_lam1p22 cfgpp_lam1p22_cubic_z2 cfgpp_lam0p09_cubic_z2)
TASK=${SLURM_ARRAY_TASK_ID:?Array task ID is required}
if [[ $ACTION == generate ]]; then
  BATCH=64
  [[ $MODEL != edm2-s ]] || BATCH=128
  /path/to/workspace/.venv/bin/python -u generate.py --model "$MODEL" --method "${NAMES[$((TASK / 3))]}" --shard "$((TASK % 3))" --shards 3 --batch "$BATCH" --stage "$STAGE" --root "$ROOT"
elif [[ $ACTION == evaluate ]]; then
  case "$MODEL" in
    edm2-s) FOLDER=generated_50k ;;
    edm2-xxl) FOLDER=generated_50k_edm2-xxl ;;
    dit-xl2) FOLDER=generated_50k_dit-xl2 ;;
  esac
  RUN="$ROOT/$FOLDER/${NAMES[$TASK]}"
  exec 9>"$RUN/evaluation_${STAGE}.lock"
  flock 9
  # Early evaluation and the regular pipeline share the same lock and results.
  if /usr/bin/python3 - "$RUN" "$STAGE" <<'PY'
import hashlib, json, sys
from pathlib import Path
run, stage = Path(sys.argv[1]), sys.argv[2]
try:
    metric = json.loads((run / f"metrics_{stage}.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    manifest = run / f"manifest_{stage}.csv"
    assert metric["config_hash"] == cfg["config_hash"]
    assert metric["stage"] == stage
    assert metric["n_generated"] == (8000 if stage == "8k" else 50000)
    assert metric["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert (run / f"hpsv2_1_{stage}.npz").is_file()
    assert (run / f"inception_{stage}.npz").is_file()
except (OSError, ValueError, KeyError, AssertionError):
    sys.exit(1)
print("Validated existing evaluation:", run.name, stage, flush=True)
PY
  then
    exit 0
  fi
  /path/to/workspace/.venv-iqa/bin/python -u evaluate.py --model "$MODEL" --method "${NAMES[$TASK]}" --stage "$STAGE" --root "$ROOT"
else
  exit 2
fi
