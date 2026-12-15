#!/usr/bin/env bash
# Submit the complete SD-3.5-medium workflow from a login node.
#
#   A  unconditional latents  4096 -> 10000   (3 Blackwell tasks)
#   B  stats --stage initial  10k convergence decision (main server)
#   C  unconditional latents 10000 -> 20000   (3 tasks; no-op if B converged)
#   D  stats --stage final    20k decision, saves stats + basis regardless
#   E  COCO-30k generation    4 methods x 4 prompt chunks, 3 tasks at a time
#   F  merge configs
#
# The first 4096 shards were copied from latent_eigenvectors_multimodel_20260917
# (same model, 40 steps, shift 3.0, seed = index) before submission.

set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this submitter on the login node, not through sbatch." >&2
    exit 2
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}
EDM2_REPO=${EDM2_REPO:-${PROJECT_ROOT}/edm2}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd35}
SHARD_DIR=${SHARD_DIR:-${OUTROOT}/_reference/uncond_latents}
STATS_DIR=${STATS_DIR:-${OUTROOT}/_reference/uncond_stats}
COCO_PROMPTS=${COCO_PROMPTS:-${OUTROOT}/_reference/prompts/coco30k.jsonl}
BASIS=${BASIS:-${STATS_DIR}/basis_0-4.pt}
MODEL=${MODEL:-stabilityai/stable-diffusion-3.5-medium}
NUM_STEPS=${NUM_STEPS:-40}
RESOLUTION=${RESOLUTION:-1024}
GUIDANCE_WEIGHT=${GUIDANCE_WEIGHT:-4.5}
INITIAL_NUM=${INITIAL_NUM:-10000}
MAX_NUM=${MAX_NUM:-20000}
MAX_PARALLEL=${MAX_PARALLEL:-3}          # number of Blackwell GPUs on node1
EXISTING_UNCOND=${EXISTING_UNCOND:-4096}  # shards already present in SHARD_DIR
# Uncond ranges: 4096->10000 as 3x1968, 10000->20000 as 3336/3336/3328 (multiples of 8)
UNCOND_BOUNDS_A=${UNCOND_BOUNDS_A:-"4096 6064 8032 10000"}
UNCOND_BOUNDS_B=${UNCOND_BOUNDS_B:-"10000 13336 16672 20000"}
# COCO chunks: a 2,000-prompt pilot for every method first, then three ~9.3k chunks
COCO_CHUNKS=${COCO_CHUNKS:-"0 2000 11334 20667 30000"}
NUM_METHODS=4

command -v sbatch >/dev/null || { echo "sbatch was not found in PATH" >&2; exit 2; }
[[ -s "${COCO_PROMPTS}" ]] || { echo "COCO prompts not found: ${COCO_PROMPTS}" >&2; exit 2; }
existing=$(find "${SHARD_DIR}" -maxdepth 1 -name 'latents_*.pt' | wc -l)
(( existing * 8 >= EXISTING_UNCOND )) || { echo "expected ${EXISTING_UNCOND} existing latents in ${SHARD_DIR}, found $((existing * 8))" >&2; exit 2; }
mkdir -p "${SCRIPT_DIR}/output" "${STATS_DIR}"

read -r -a bounds_a <<< "${UNCOND_BOUNDS_A}"
read -r -a bounds_b <<< "${UNCOND_BOUNDS_B}"
read -r -a chunks <<< "${COCO_CHUNKS}"
tasks_a=$(( ${#bounds_a[@]} - 1 ))
tasks_b=$(( ${#bounds_b[@]} - 1 ))
tasks_e=$(( (${#chunks[@]} - 1) * NUM_METHODS ))

export PROJECT_ROOT EDM2_REPO PYTHON OUTROOT SHARD_DIR STATS_DIR COCO_PROMPTS BASIS MODEL
export NUM_STEPS RESOLUTION GUIDANCE_WEIGHT INITIAL_NUM MAX_NUM NUM_METHODS

a=$(sbatch --parsable --array="0-$((tasks_a - 1))%${MAX_PARALLEL}" --job-name=sd35-uncond-a \
    --export=ALL,BOUNDS="${UNCOND_BOUNDS_A}" "${SCRIPT_DIR}/run_uncond_latents.sh"); a=${a%%;*}
b=$(sbatch --parsable --dependency="afterok:${a}" --job-name=sd35-stats-initial \
    --export=ALL,STAGE=initial "${SCRIPT_DIR}/run_uncond_stats.sh"); b=${b%%;*}
c=$(sbatch --parsable --dependency="afterok:${b}" --array="0-$((tasks_b - 1))%${MAX_PARALLEL}" --job-name=sd35-uncond-b \
    --export=ALL,BOUNDS="${UNCOND_BOUNDS_B}",SKIP_MARKER="${STATS_DIR}/converged_at_${INITIAL_NUM}" \
    "${SCRIPT_DIR}/run_uncond_latents.sh"); c=${c%%;*}
d=$(sbatch --parsable --dependency="afterok:${c}" --job-name=sd35-stats-final \
    --export=ALL,STAGE=final "${SCRIPT_DIR}/run_uncond_stats.sh"); d=${d%%;*}
e=$(sbatch --parsable --dependency="afterok:${d}" --array="0-$((tasks_e - 1))%${MAX_PARALLEL}" --job-name=sd35-generate \
    --export=ALL,CHUNKS="${COCO_CHUNKS}" "${SCRIPT_DIR}/run_generate.sh"); e=${e%%;*}
f=$(sbatch --parsable --dependency="afterok:${e}" --job-name=sd35-merge \
    --export=ALL "${SCRIPT_DIR}/run_merge.sh"); f=${f%%;*}

cat <<EOF
submitted SD-3.5-medium workflow (outputs under ${OUTROOT})
  A uncond latents ${bounds_a[0]}->${bounds_a[-1]}: ${a}_[0-$((tasks_a - 1))]%${MAX_PARALLEL}
  B stats initial (${INITIAL_NUM}):               ${b}
  C uncond latents ${bounds_b[0]}->${bounds_b[-1]}: ${c}_[0-$((tasks_b - 1))]%${MAX_PARALLEL} (no-op if B converged)
  D stats final (${MAX_NUM}) + basis:              ${d}
  E COCO-30k generation (${NUM_METHODS} methods):   ${e}_[0-$((tasks_e - 1))]%${MAX_PARALLEL}
  F merge configs:                                 ${f}
EOF
echo "${a} ${b} ${c} ${d} ${e} ${f}" > "${SCRIPT_DIR}/output/last_submission_job_ids.txt"
