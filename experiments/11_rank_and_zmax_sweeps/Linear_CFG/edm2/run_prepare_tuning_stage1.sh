#!/bin/bash
#SBATCH --job-name=prep_tune1
#SBATCH --account=ms
#SBATCH --partition=node1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:bk:1
#SBATCH --time=96:00:00
#SBATCH --output=output/%j_tune1_prepare_res.txt
#SBATCH --error=output/%j_tune1_prepare_err.txt


set -euo pipefail
cd /path/to/workspace/Linear_CFG/edm2

PYTHON=/path/to/workspace/.venv/bin/python3
PCS_SPECS=(0-0 0-1 0-2 0-3 0-4 0-9)

for PCS in "${PCS_SPECS[@]}"; do
    BASIS="edm2-img512-s-uncond/basis_${PCS}.pt"
    if [ -f "$BASIS" ]; then
        echo "exists: $BASIS"
        continue
    fi
    "$PYTHON" precompute_uncond_basis.py \
        --shrink_pcs "$PCS" \
        --out "$BASIS"
done

"$PYTHON" - <<'PY'
import torch
import tuning_stage1_common as p
for pcs in p.PCS_SPECS:
    path = f"edm2-img512-s-uncond/basis_{pcs}.pt"
    payload = torch.load(path, map_location="cpu")
    end = int(pcs.split("-")[1])
    expected = list(range(end + 1))
    assert payload["selected"] == expected, (path, payload["selected"], expected)
    print(path, payload["U"].shape, payload["selected"])
print("all six tuning bases validated")
PY
