#!/usr/bin/env bash
# Convergence check + mean/covariance/basis (STAGE=initial: 10k decision, STAGE=final: 20k).
# CPU only: the randomized eigensolver is light for a 16,384-dim latent.
#SBATCH --job-name=sd15-stats
#SBATCH --account=ms
#SBATCH --chdir=/path/to/workspace/Linear_CFG
#SBATCH --output=/path/to/workspace/Linear_CFG/sd15/output/%A_stats_%x_res.txt
#SBATCH --error=/path/to/workspace/Linear_CFG/sd15/output/%A_stats_%x_err.txt
#SBATCH --partition=node2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 24:00:00
set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/path/to/workspace/Linear_CFG}
PYTHON=${PYTHON:-/path/to/workspace/.venv/bin/python}
OUTROOT=${OUTROOT:-/path/to/outputs/generated_sd15}
STAGE=${STAGE:?STAGE must be initial or final}
INITIAL_NUM=${INITIAL_NUM:-10000}
MAX_NUM=${MAX_NUM:-20000}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/edm2${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
echo "stats stage ${STAGE} (${INITIAL_NUM} -> ${MAX_NUM}) on ${HOSTNAME}"
"${PYTHON}" -m sd15.prepare_uncond_stats \
    --shard_dir "${OUTROOT}/_reference/uncond_latents" --outdir "${OUTROOT}/_reference/uncond_stats" \
    --stage "${STAGE}" --device cpu \
    --initial_num "${INITIAL_NUM}" --max_num "${MAX_NUM}" --comparison_num 5000 --probe_size 512 \
    --rank 6 --top_k 5 --oversample 8 --power_iters 2 --z_max_list 2,2.5 \
    --max_principal_angle_deg 5 --max_projector_distance 0.05 --max_eigenvalue_rel_change 0.05 \
    --min_relative_eigengap 0.02 --max_gain_mean_abs_diff 0.02 --max_damped_output_rel_rmse 0.01
echo "stats stage ${STAGE} complete"
