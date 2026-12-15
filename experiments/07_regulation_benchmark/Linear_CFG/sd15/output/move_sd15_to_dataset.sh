#!/usr/bin/env bash
# Move /path/to/outputs/generated_sd15 -> /path/to/outputs/generated_sd15 (different disks).
# Per entry: cp -a, compare file list + sizes, byte-compare (diff -r), then remove the source entry.
set -uo pipefail
SRC=/path/to/outputs/generated_sd15; DST=/path/to/outputs/generated_sd15
mkdir -p "$DST"
for e in $(ls "${SRC:?}"); do
  t0=$(date +%s)
  cp -a "$SRC/$e" "$DST/" || { echo "$(date +%T) $e: COPY FAILED, source kept"; continue; }
  m1=$(cd "$SRC" && find "$e" \( -type f -printf 'f %p %s\n' \) -o \( -type d -printf 'd %p\n' \) | sort | md5sum)
  m2=$(cd "$DST" && find "$e" \( -type f -printf 'f %p %s\n' \) -o \( -type d -printf 'd %p\n' \) | sort | md5sum)
  if [ "$m1" = "$m2" ] && diff -rq "$SRC/$e" "$DST/$e" >/dev/null; then
    rm -rf "${SRC:?}"/"${e:?}"; echo "$(date +%T) moved $e ($(du -sh "$DST/$e" | cut -f1), $(( $(date +%s) - t0 ))s)"
  else echo "$(date +%T) $e: VERIFY FAILED, source kept"; fi
done
rmdir "$SRC" 2>/dev/null && echo "removed empty $SRC" || ls -la "$SRC"
df -h /models /path/to/datasets; echo "finished $(date)"
