#!/usr/bin/env bash
# Block X floors: the untrained backbones of the heterogeneous (lumchroma) and the luminance-luminance (lum) pairs, seeds 0 and 1 (readouts.json).
# One process at a time, nice 19.
set -uo pipefail
cd "$(dirname "$0")"
for s in 0 1; do
  for v in lumchroma lum; do
    d="runs/floor_${v}_s$s"
    [ -f "$d/readouts.json" ] && continue
    mkdir -p "$d"
    echo "$(date)  floor $v seed $s"
    nice -n 19 python readouts.py --untrained --views "$v" --seed "$s" --out "$d/readouts.json" --workers 8 < /dev/null || echo "$(date)  floor $v seed $s FAILED"
  done
done
echo "$(date)  x floors done"
