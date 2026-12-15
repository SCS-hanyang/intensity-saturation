#!/usr/bin/env bash
# Queue the SD-1.5 COCO-50k benchmark on two node2 L40S:
#   smoke (L40S, after the 20k->40k latent tasks): stock check + 32 images x 14 runs, 20k basis
#   generation array: 14 runs x 2 shards = 28 tasks, two at a time (both GPUs on the same run),
#   after the 40k stats job and the smoke test both succeed. The stats job saves the 40k
#   basis even if convergence checks fail.
set -euo pipefail
D=/path/to/workspace/Linear_CFG/sd15
LATENTS=${LATENTS:?latent job ids, colon separated}
STATS=${STATS:?40k stats job id}
SM=$(sbatch --parsable --gres=gpu:l40s:1 --dependency=afterok:${LATENTS} "${D}/run_smoke_generate.sh")
G=$(sbatch --parsable --array=0-27%2 --dependency=afterok:${STATS}:${SM} "${D}/run_generate.sh")
echo "smoke=${SM} generation=${G}"

# 2026-12-09 21:0x: first smoke (85849) failed only on a too-strict fp16 tolerance (5.0% vs
# stock fp16 pipeline; fp32 vs fp32 agrees to 1e-5). Smoke now checks fp32. Resubmitted:
#   smoke 85915 (no dependency; 40k stats 85833 already done), generation 85916 afterok:85915
# 2026-12-09 21:0x: smoke 85915 passed the fp32 check (4.8e-5) but hit OOM in VAE decode
# (decode_batch 16 on 44 GB L40S). decode_batch default -> 4, expandable_segments on, smoke now
# uses the 40k basis. Resubmitted: smoke 85919, generation 85920 afterok:85919
# 2026-12-09 21:1x: smoke 85919 failed in VAE decode postprocess (autograd was on in generate.py,
# also the cause of the earlier OOM). Added torch.set_grad_enabled(False); direct L40S test of
# cfg__ours and fdg__ours passed (0.96 img/s, ~440 KB/PNG). Resubmitted: smoke 85922, generation 85923
# smoke 85922 hit the resume guard on stale smoke configs; smoke now clears smoke/ first. Resubmitted: smoke 85924, generation 85925
# 2026-12-10 01:1x: node2 L40S GPU-581c68c4-a895-2d79-98e9-a3f26ef44b29 has uncorrectable ECC errors
# (85925_1 died at 5,152 images; 85925_2..27 failed on it). Only one healthy L40S for now:
#   85925_0 (cfg__base shard 0) keeps running; tasks 1-27 resubmitted as 86029 with throttle 1 after it.
#   run_generate.sh requeues itself if handed the faulty GPU (--requeue, logs appended).
#   Second GPU back: scontrol update JobId=86029 ArrayTaskThrottle=2 ; move a running task: move_task.sh
# 2026-12-10 11:4x: three L40S free -> ArrayTaskThrottle raised to 2 on 86029
# 2026-12-10 14:xx: switched to CFG weight 12.5 for cfg / apg (r=12.5) / cfgpp (lambda=1.0) / interval,
#   base+ours (8 runs, generate_w12p5.py wrapper; generate.py/methods.py unchanged so the 7.5 runs can resume).
#   86029 cancelled (cfg__base 7.5 complete; cfg__ours 7.5 partial, kept). smoke 86300, array 86301 (0-15%2, afterok smoke).
# 2026-12-11 21:2x: only one healthy L40S available (one faulty, two held by other users); the second
#   throttle slot kept landing on the faulty GPU. Kept 86301_7 (apg_w12p5__ours shard 1) on its L40S,
#   cancelled 86301_{3,4,5,6,8,9,11,12,13,14,15} and resubmitted the same task ids on A100:
#   86993 (--gres=gpu:a100:1, %4). Same batch/shards/code, so partially written runs resume.
