#!/usr/bin/env bash
# Extend the SD-1.5 unconditional sample prefix from 20k to 40k (same seeds = index).
# Four 5k tasks on node2 A100s (at most two at once), then a CPU stats job that reuses
# --stage final with initial_num=20000/max_num=40000: it compares the 20k eigensystem
# with the 39,488-sample one, probes the last 512 rows, and saves stats/basis from all
# 40k into uncond_stats (the 20k result was copied to uncond_stats_20k beforehand).
set -euo pipefail
D=/path/to/workspace/Linear_CFG/sd15
A=$(BOUNDS="20000 25000 30000 35000 40000" sbatch --parsable --array=0-3%2 --export=ALL "${D}/run_uncond_latents.sh")
S=$(STAGE=final INITIAL_NUM=20000 MAX_NUM=40000 sbatch --parsable --job-name=sd15-stats-40k \
    --dependency=afterok:${A} --export=ALL "${D}/run_uncond_stats.sh")
echo "latents ${A}  stats ${S}"

# 2026-12-09 change: only one A100 was free, so 85809 kept task 0 ([20k,25k) on A100);
# tasks 1-3 and the stats job were cancelled and the rest was resubmitted on two L40S:
#   BOUNDS="25000 32504 40000" sbatch --array=0-1 --gres=gpu:l40s:1 run_uncond_latents.sh   -> 85832
#   stats final 20k->40k after 85809_0 and 85832                                             -> 85833
