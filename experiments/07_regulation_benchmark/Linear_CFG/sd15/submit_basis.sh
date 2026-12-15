#!/usr/bin/env bash
# Submit the SD-1.5 unconditional basis pipeline on two node2 A100s:
#   A: two GPU tasks, [0,5k) and [5k,10k)
#   B: two GPU tasks, [10k,15k) and [15k,20k); task i starts as soon as A task i ends
#      (aftercorr) and stops early once converged_at_10000 appears
#   S1: CPU stats, initial 10k decision (after A)
#   S2: CPU stats, final 20k decision (after B and S1; no-op if S1 converged)
set -euo pipefail
D=/path/to/workspace/Linear_CFG/sd15
STATS=/path/to/outputs/generated_sd15/_reference/uncond_stats
mkdir -p "${STATS}" /path/to/outputs/generated_sd15/_reference/uncond_latents
A=$(BOUNDS="0 5000 10000" sbatch --parsable --array=0-1 --export=ALL "${D}/run_uncond_latents.sh")
B=$(BOUNDS="10000 15000 20000" SKIP_MARKER="${STATS}/converged_at_10000" \
    sbatch --parsable --array=0-1 --dependency=aftercorr:${A} --export=ALL "${D}/run_uncond_latents.sh")
S1=$(STAGE=initial sbatch --parsable --job-name=sd15-stats-initial --dependency=afterok:${A} --export=ALL "${D}/run_uncond_stats.sh")
S2=$(STAGE=final sbatch --parsable --job-name=sd15-stats-final --dependency=afterok:${B}:${S1} --export=ALL "${D}/run_uncond_stats.sh")
echo "latents A=${A} B=${B}  stats initial=${S1} final=${S2}"
