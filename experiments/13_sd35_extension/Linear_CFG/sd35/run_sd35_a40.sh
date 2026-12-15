#!/usr/bin/env bash
# Complete SD-3.5-medium workflow on the main server's A40 GPUs (8 in parallel):
#
#   A  unconditional latents  4096 -> 10000   (8 tasks)
#   B  stats --stage initial  10k convergence decision
#   C  unconditional latents 10000 -> 20000   (8 tasks; no-op if B converged)
#   D  stats --stage final    20k decision, saves stats + basis regardless
#   E  COCO generation, first LIMIT prompts, 4 methods x 2 chunks (8 tasks)
#   F  merge configs
#   G  FID/P/R/IS/CLIP/sat/contrast (array 0-3)      H  HPSv2.1 + ECA@10 (array 0-3)
#   S  summary + paired statistics
#   R  1024-px COCO reference (skips if present)
#
# Every job runs on --partition=main with --gres=gpu:a40:1. The worker scripts keep
# node1/Blackwell defaults in their #SBATCH headers; the flags here override them.

set -euo pipefail
if [[ -n "${SLURM_JOB_ID:-}" ]]; then echo "run on the login node" >&2; exit 2; fi
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}
EDM2_REPO=${EDM2_REPO:-${PROJECT_ROOT}/edm2}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd35}
SHARD_DIR=${SHARD_DIR:-${OUTROOT}/_reference/uncond_latents}
STATS_DIR=${STATS_DIR:-${OUTROOT}/_reference/uncond_stats}
COCO_PROMPTS=${COCO_PROMPTS:-${OUTROOT}/_reference/prompts/coco30k.jsonl}
BASIS=${BASIS:-${STATS_DIR}/basis_0-4.pt}
REAL_FEATURES=${REAL_FEATURES:-${OUTROOT}/_reference/coco2017_val_inception_1024.pt}
MODEL=${MODEL:-stabilityai/stable-diffusion-3.5-medium}
NUM_STEPS=${NUM_STEPS:-40}
RESOLUTION=${RESOLUTION:-1024}
GUIDANCE_WEIGHT=${GUIDANCE_WEIGHT:-4.5}
INITIAL_NUM=${INITIAL_NUM:-10000}
MAX_NUM=${MAX_NUM:-20000}
LIMIT=${LIMIT:-5000}
NUM_METHODS=4
GPUS=${GPUS:-8}
GPU_FLAGS=(--partition=main --gres=gpu:a40:1 --cpus-per-task=4 --mem=32G)
# shard-aligned (multiples of 8) boundaries, 8 ranges each
UNCOND_BOUNDS_A=${UNCOND_BOUNDS_A:-"4096 4832 5568 6304 7040 7776 8512 9248 10000"}
UNCOND_BOUNDS_B=${UNCOND_BOUNDS_B:-"10000 11248 12496 13744 14992 16240 17488 18736 20000"}
COCO_CHUNKS=${COCO_CHUNKS:-"0 2500 5000"}

command -v sbatch >/dev/null || { echo "sbatch not found" >&2; exit 2; }
[[ -s "${COCO_PROMPTS}" ]] || { echo "COCO prompts not found: ${COCO_PROMPTS}" >&2; exit 2; }
existing=$(find "${SHARD_DIR}" -maxdepth 1 -name 'latents_*.pt' | wc -l)
(( existing * 8 >= 4096 )) || { echo "expected 4096 existing latents in ${SHARD_DIR}, found $((existing * 8))" >&2; exit 2; }
if squeue -u "$(whoami)" -h -o "%j" | grep -q '^sd35'; then
    echo "sd35 jobs are still queued; cancel them first (scancel) to avoid a tangled chain" >&2; exit 2
fi
read -r -a ba <<< "${UNCOND_BOUNDS_A}"; read -r -a bb <<< "${UNCOND_BOUNDS_B}"; read -r -a chunks <<< "${COCO_CHUNKS}"
[[ "${chunks[-1]}" == "${LIMIT}" ]] || { echo "COCO_CHUNKS must end at LIMIT=${LIMIT}" >&2; exit 2; }
ta=$(( ${#ba[@]} - 1 )); tb=$(( ${#bb[@]} - 1 )); te=$(( (${#chunks[@]} - 1) * NUM_METHODS ))
mkdir -p "${SCRIPT_DIR}/output" "${STATS_DIR}"
export PROJECT_ROOT EDM2_REPO PYTHON OUTROOT SHARD_DIR STATS_DIR COCO_PROMPTS BASIS REAL_FEATURES MODEL
export NUM_STEPS RESOLUTION GUIDANCE_WEIGHT INITIAL_NUM MAX_NUM NUM_METHODS LIMIT

sub() { local id; id=$(sbatch --parsable "$@"); echo "${id%%;*}"; }

r=$(sub --job-name=sd35-realref --export=ALL "${SCRIPT_DIR}/run_real_reference.sh")
a=$(sub "${GPU_FLAGS[@]}" --array="0-$((ta - 1))%${GPUS}" --job-name=sd35-uncond-a \
    --export=ALL,BOUNDS="${UNCOND_BOUNDS_A}" "${SCRIPT_DIR}/run_uncond_latents.sh")
b=$(sub --dependency="afterok:${a}" --job-name=sd35-stats-initial --export=ALL,STAGE=initial "${SCRIPT_DIR}/run_uncond_stats.sh")
c=$(sub "${GPU_FLAGS[@]}" --dependency="afterok:${b}" --array="0-$((tb - 1))%${GPUS}" --job-name=sd35-uncond-b \
    --export=ALL,BOUNDS="${UNCOND_BOUNDS_B}",SKIP_MARKER="${STATS_DIR}/converged_at_${INITIAL_NUM}" "${SCRIPT_DIR}/run_uncond_latents.sh")
d=$(sub --dependency="afterok:${c}" --job-name=sd35-stats-final --export=ALL,STAGE=final "${SCRIPT_DIR}/run_uncond_stats.sh")
e=$(sub "${GPU_FLAGS[@]}" --dependency="afterok:${d}" --array="0-$((te - 1))%${GPUS}" --job-name=sd35-generate \
    --export=ALL,CHUNKS="${COCO_CHUNKS}" "${SCRIPT_DIR}/run_generate.sh")
f=$(sub --dependency="afterok:${e}" --job-name=sd35-merge --export=ALL "${SCRIPT_DIR}/run_merge.sh")
g=$(sub --dependency="afterok:${f}:${r}" --array="0-$((NUM_METHODS - 1))%4" --job-name=sd35-evaluate --export=ALL "${SCRIPT_DIR}/run_evaluate.sh")
h=$(sub --dependency="afterok:${f}" --array="0-$((NUM_METHODS - 1))%4" --job-name=sd35-hps-eca --export=ALL "${SCRIPT_DIR}/run_hps_eca.sh")
s=$(sub --dependency="afterok:${g}:${h}" --job-name=sd35-summary --export=ALL "${SCRIPT_DIR}/run_summary.sh")

cat <<EOF
submitted SD-3.5-medium workflow on main/A40 x${GPUS} (outputs under ${OUTROOT})
  R real reference @${RESOLUTION}:         ${r}
  A uncond latents ${ba[0]}->${ba[-1]}:   ${a}_[0-$((ta - 1))]%${GPUS}
  B stats initial (${INITIAL_NUM}):          ${b}
  C uncond latents ${bb[0]}->${bb[-1]}:  ${c}_[0-$((tb - 1))]%${GPUS} (no-op if B converged)
  D stats final (${MAX_NUM}) + basis:         ${d}
  E COCO generation, first ${LIMIT}:      ${e}_[0-$((te - 1))]%${GPUS}
  F merge configs:                     ${f}
  G FID/P/R/IS/CLIP/sat/contrast:      ${g}_[0-3]
  H HPSv2.1 + ECA@10:                  ${h}_[0-3]
  S summary + paired stats:            ${s}  -> ${OUTROOT}/results_n${LIMIT}.md
EOF
echo "${r} ${a} ${b} ${c} ${d} ${e} ${f} ${g} ${h} ${s}" > "${SCRIPT_DIR}/output/last_a40_job_ids.txt"
