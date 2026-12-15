#!/usr/bin/env bash
# Pilot chain after the unconditional statistics (job D) are ready:
#
#   R  COCO val Inception reference at 1024      (main A40)
#   E  COCO generation, first LIMIT prompts, 4 methods x chunks   (node1 Blackwell, 3 at a time)
#   F  merge per-range configs                   (main)
#   G  FID/P/R/IS/CLIP/sat/contrast, array 0-3   (main A40)
#   H  HPSv2.1 + ECA@10, array 0-3               (main A40, .venv-iqa)
#   S  summary table + paired statistics         (main)
#
# Usage: AFTER_JOB=<stats-final job id> bash run_sd35_pilot.sh

set -euo pipefail
if [[ -n "${SLURM_JOB_ID:-}" ]]; then echo "run on the login node" >&2; exit 2; fi
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}
EDM2_REPO=${EDM2_REPO:-${PROJECT_ROOT}/edm2}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd35}
STATS_DIR=${STATS_DIR:-${OUTROOT}/_reference/uncond_stats}
COCO_PROMPTS=${COCO_PROMPTS:-${OUTROOT}/_reference/prompts/coco30k.jsonl}
BASIS=${BASIS:-${STATS_DIR}/basis_0-4.pt}
REAL_FEATURES=${REAL_FEATURES:-${OUTROOT}/_reference/coco2017_val_inception_1024.pt}
MODEL=${MODEL:-stabilityai/stable-diffusion-3.5-medium}
NUM_STEPS=${NUM_STEPS:-40}
RESOLUTION=${RESOLUTION:-1024}
GUIDANCE_WEIGHT=${GUIDANCE_WEIGHT:-4.5}
LIMIT=${LIMIT:-5000}
COCO_CHUNKS=${COCO_CHUNKS:-"0 1668 3336 5000"}   # 12 tasks of ~1.7k images, 3 at a time
MAX_PARALLEL=${MAX_PARALLEL:-3}
GEN_PARTITION=${GEN_PARTITION:-node1}      # node1 (gpu:bk) or main (gpu:a40)
GEN_GRES=${GEN_GRES:-gpu:bk:1}
NUM_METHODS=4
AFTER_JOB=${AFTER_JOB:-}

read -r -a chunks <<< "${COCO_CHUNKS}"
[[ "${chunks[-1]}" == "${LIMIT}" ]] || { echo "COCO_CHUNKS must end at LIMIT=${LIMIT}" >&2; exit 2; }
tasks_e=$(( (${#chunks[@]} - 1) * NUM_METHODS ))
mkdir -p "${SCRIPT_DIR}/output"
export PROJECT_ROOT EDM2_REPO PYTHON OUTROOT STATS_DIR COCO_PROMPTS BASIS REAL_FEATURES MODEL
export NUM_STEPS RESOLUTION GUIDANCE_WEIGHT NUM_METHODS LIMIT

dep_e=()
[[ -n "${AFTER_JOB}" ]] && dep_e=(--dependency="afterok:${AFTER_JOB}")

r=$(sbatch --parsable --job-name=sd35-realref --export=ALL "${SCRIPT_DIR}/run_real_reference.sh"); r=${r%%;*}
e=$(sbatch --parsable "${dep_e[@]}" --partition="${GEN_PARTITION}" --gres="${GEN_GRES}" --array="0-$((tasks_e - 1))%${MAX_PARALLEL}" --job-name=sd35-generate \
    --export=ALL,CHUNKS="${COCO_CHUNKS}" "${SCRIPT_DIR}/run_generate.sh"); e=${e%%;*}
f=$(sbatch --parsable --dependency="afterok:${e}" --job-name=sd35-merge --export=ALL "${SCRIPT_DIR}/run_merge.sh"); f=${f%%;*}
g=$(sbatch --parsable --dependency="afterok:${f}:${r}" --array="0-$((NUM_METHODS - 1))%2" --job-name=sd35-evaluate \
    --export=ALL "${SCRIPT_DIR}/run_evaluate.sh"); g=${g%%;*}
h=$(sbatch --parsable --dependency="afterok:${f}" --array="0-$((NUM_METHODS - 1))%2" --job-name=sd35-hps-eca \
    --export=ALL "${SCRIPT_DIR}/run_hps_eca.sh"); h=${h%%;*}
s=$(sbatch --parsable --dependency="afterok:${g}:${h}" --job-name=sd35-summary --export=ALL "${SCRIPT_DIR}/run_summary.sh"); s=${s%%;*}

cat <<EOF
submitted SD-3.5 pilot (first ${LIMIT} prompts, outputs under ${OUTROOT})
  R real reference @${RESOLUTION}:      ${r}
  E generation (${NUM_METHODS} methods):   ${e}_[0-$((tasks_e - 1))]%${MAX_PARALLEL}${AFTER_JOB:+ after ${AFTER_JOB}}
  F merge configs:                  ${f}
  G FID/P/R/IS/CLIP/sat/contrast:   ${g}_[0-3]
  H HPSv2.1 + ECA@10:               ${h}_[0-3]
  S summary + paired stats:         ${s}  -> ${OUTROOT}/results_n${LIMIT}.md
EOF
echo "${r} ${e} ${f} ${g} ${h} ${s}" > "${SCRIPT_DIR}/output/last_pilot_job_ids.txt"
