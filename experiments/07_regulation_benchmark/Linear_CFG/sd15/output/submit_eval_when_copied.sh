#!/usr/bin/env bash
# For each run: wait until its transfer stream reports rc=0 0, check 50,000 PNGs and no partial
# files on main, then submit that run's evaluation task on A40.
cd /path/to/workspace/Linear_CFG/sd15
RUNS=(cfg_w12p5__base cfg_w12p5__ours apg_w12p5__base apg_w12p5__ours cfgpp_l1p0__base cfgpp_l1p0__ours interval_w12p5__base interval_w12p5__ours)
declare -A done
# restart 18:4x: runs 0-3 already submitted (87196 87199 87200 87202)
for r in cfg_w12p5__base cfg_w12p5__ours apg_w12p5__base apg_w12p5__ours; do done[$r]=1; done
while [ ${#done[@]} -lt ${#RUNS[@]} ]; do
  for k in "${!RUNS[@]}"; do
    r=${RUNS[$k]}; [ -n "${done[$r]:-}" ] && continue
    line=$(grep " $r rc=" output/transfer_to_main.log) || continue
    n=$(find /path/to/outputs/generated_sd15/$r -name '*.png' | wc -l)
    if [[ "$line" == *"rc=0 0"* && $n -eq 50000 ]]; then
      j=$(sbatch --parsable --array=$k run_evaluate_main.sh); echo "$(date +%T) $r copied ($n PNG) -> eval $j"
    else
      echo "$(date +%T) $r copy problem: '$line' png=$n -> not submitted"
    fi
    done[$r]=1
  done
  sleep 30
done
echo "all handled"
