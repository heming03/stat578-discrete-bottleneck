#!/usr/bin/env bash
# Run attributes.py on every finished run that has no attributes.json yet (one visible GPU, nice 19).
#     CUDA_VISIBLE_DEVICES=3 nohup bash run_attributes.sh > attributes.log 2>&1 &
# PATTERNS="V4_s0 V128_s* cont_s*"  restricts the runs (shell globs relative to runs/); the untrained floors are read with --untrained.
set -uo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-runs}"; WORKERS="${WORKERS:-10}"; NICE="${NICE:-nice -n 19}"
PATTERNS="${PATTERNS:-*}"
for pat in $PATTERNS; do
  for d in "$OUT"/$pat/; do
    name=$(basename "$d")
    [ -f "$d/attributes.json" ] && continue
    case "$name" in
      floor_s*)   seed="${name#floor_s}"
                  [ -f "$d/readouts.json" ] || continue
                  echo "$(date)  attributes $name (untrained)"
                  $NICE python attributes.py --untrained --seed "$seed" --out "$d/attributes.json" --workers "$WORKERS" < /dev/null || echo "$(date)  $name FAILED" ;;
      c100_*)     continue ;;      # CIFAR-100-trained runs: the CIFAR-10 attribute tasks are not the question there
      *)          [ -f "$d/game.pt" ] || continue
                  echo "$(date)  attributes $name"
                  $NICE python attributes.py --ckpt "$d/game.pt" --workers "$WORKERS" < /dev/null || echo "$(date)  $name FAILED" ;;
    esac
  done
done
echo "$(date)  attributes done"
