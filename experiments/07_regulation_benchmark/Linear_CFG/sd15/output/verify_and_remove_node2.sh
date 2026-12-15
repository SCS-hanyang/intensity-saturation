#!/usr/bin/env bash
# After transfer_to_main.sh: for each entry, require both tar exit codes 0 and identical
# (relative path, size) manifests on node2 and main; only then delete that entry on node2.
# Finally remove node2's generated_sd15 directory if it is empty.
set -uo pipefail
D=/path/to/workspace/Linear_CFG/sd15/output
LOG=$D/transfer_to_main.log
until grep -q "all streams finished" $LOG; do sleep 60; done
ENTRIES=(cfg_w12p5__base cfg_w12p5__ours apg_w12p5__base apg_w12p5__ours cfgpp_l1p0__base cfgpp_l1p0__ours
         interval_w12p5__base interval_w12p5__ours cfg__base cfg__ours _reference smoke smoke_w12p5)
for e in "${ENTRIES[@]}"; do
  line=$(grep " $e rc=" $LOG)
  if [[ "$line" != *"rc=0 0"* ]]; then echo "$(date +%T) KEEP $e: transfer '$line'"; continue; fi
  m=$(cd /path/to/outputs/generated_sd15 && find "$e" -type f -printf '%p %s\n' | sort | md5sum | cut -c1-32)
  mc=$(cd /path/to/outputs/generated_sd15 && find "$e" -type f | wc -l)
  n=$(srun -p node2 -A ms --ntasks=1 --cpus-per-task=1 --mem=1G -t 00:20:00 -J sd15-verify bash -c \
      "cd /path/to/outputs/generated_sd15 && find '$e' -type f -printf '%p %s\n' | sort | md5sum | cut -c1-32" 2>/dev/null)
  if [[ -n "$m" && "$m" == "$n" ]]; then
    srun -p node2 -A ms --ntasks=1 --cpus-per-task=1 --mem=1G -t 01:00:00 -J sd15-rm \
         rm -rf "/path/to/outputs/generated_sd15/$e" 2>/dev/null
    echo "$(date +%T) REMOVED node2 $e ($mc files, manifest $m)"
  else
    echo "$(date +%T) KEEP $e: manifest main=$m node2=$n"
  fi
done
srun -p node2 -A ms --ntasks=1 --mem=1G -t 00:05:00 -J sd15-rm bash -c \
  'rmdir /path/to/outputs/generated_sd15 2>/dev/null && echo "node2 generated_sd15 removed" || { echo "node2 leftovers:"; ls -la /path/to/outputs/generated_sd15; }; df -h /models | tail -1' 2>/dev/null
echo "finished $(date)"
