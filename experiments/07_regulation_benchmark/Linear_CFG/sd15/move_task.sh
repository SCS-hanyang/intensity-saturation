#!/usr/bin/env bash
# Stop running SD-1.5 generation tasks and put them back in the queue; each restarts on the next
# free healthy L40S and resumes from the PNGs already written (a partly done batch is redone whole).
#   bash move_task.sh 86xxx_5 [86xxx_6 ...]
# When a second L40S is healthy again, let two tasks run at once instead of moving anything:
#   scontrol update JobId=<array job id> ArrayTaskThrottle=2
set -euo pipefail
for task in "$@"; do
  scontrol requeue "${task}"
  echo "requeued ${task}"
done
