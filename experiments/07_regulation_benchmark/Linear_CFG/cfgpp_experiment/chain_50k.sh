#!/usr/bin/env bash
# Submit one model's 50k extension via submit.py, then queue the next model's chain
# job to start only after this model's report job succeeds (afterok), preserving
# the edm2-s -> edm2-xxl -> dit-xl2 order without modifying identity-checked files.
set -euo pipefail
cd /path/to/workspace/Linear_CFG/cfgpp_experiment
MODEL=$1; CUBIC=$2; shift 2   # remaining args: NEXT_MODEL NEXT_CUBIC [NEXT_NEXT_MODEL NEXT_NEXT_CUBIC ...]
/usr/bin/python3 submit.py --stage 50k --model "$MODEL" --selected-cubic "$CUBIC"
REPORT=$(/usr/bin/python3 -c "import json;j=json.load(open('jobs_50k_${MODEL}_${CUBIC}.json'));print([x for x in j if x['action']=='report'][0]['job_id'])")
echo "$MODEL/$CUBIC submitted; report job $REPORT"
if [[ $# -ge 2 ]]; then
  NEXT=$(sbatch --parsable --account=ms --partition=main --ntasks=1 --cpus-per-task=1 --mem=1G --time=00:10:00 \
    --dependency=afterok:"$REPORT" --job-name="chain50k_$1" --output=logs/chain50k_$1_%j.log "$0" "$@")
  echo "queued chain for $1/$2 as job $NEXT (afterok:$REPORT)"
fi
