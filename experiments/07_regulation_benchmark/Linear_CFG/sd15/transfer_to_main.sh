#!/usr/bin/env bash
# Copy node2:/path/to/outputs/generated_sd15 to the main server's /path/to/outputs/generated_sd15
# (node2's /models is a local disk; no direct ssh between nodes). Each top-level entry is streamed as
# a tar through `srun` (CPU-only step on node2) and unpacked on main; 4 streams in parallel.
# Originals on node2 are kept. Run on the main server.
set -uo pipefail
ENTRIES=(cfg_w12p5__base cfg_w12p5__ours apg_w12p5__base apg_w12p5__ours cfgpp_l1p0__base cfgpp_l1p0__ours
         interval_w12p5__base interval_w12p5__ours cfg__base cfg__ours _reference smoke smoke_w12p5)
mkdir -p /path/to/outputs/generated_sd15
copy() {
  local e=$1 t0=$(date +%s)
  srun -p node2 -A ms --ntasks=1 --cpus-per-task=2 --mem=2G -t 04:00:00 -J sd15-xfer \
       tar -C /path/to/outputs/generated_sd15 -cf - "$e" | tar -xf - -C /path/to/outputs/generated_sd15
  local rc=("${PIPESTATUS[@]}")
  echo "$(date +%T) $e rc=${rc[*]} $(( $(date +%s) - t0 ))s"
}
export -f copy
printf '%s\n' "${ENTRIES[@]}" | xargs -P 4 -I{} bash -c 'copy {}'
echo "all streams finished $(date)"
