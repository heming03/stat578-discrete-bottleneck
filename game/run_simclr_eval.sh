#!/usr/bin/env bash
# Block H evaluation of the SimCLR runs in a list file: the validated attribute evaluation (attributes.py --core, descriptive) for every run, and the
# code analysis (simclr_code_analysis.py: H, I(code; class), eta) for the runs with a bit projection (names containing 'simclrb').
#     CUDA_VISIBLE_DEVICES=3 nohup bash run_simclr_eval.sh names_h1.txt > simclr_eval_h1.log 2>&1 < /dev/null &
# Outputs that exist are skipped.  One process at a time, nice 19.
set -uo pipefail
cd "$(dirname "$0")"
LIST="${1:?usage: run_simclr_eval.sh <list file>}"
WORKERS="${WORKERS:-8}"; NICE="${NICE:-nice -n 19}"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "runs/$name/game.pt" ] || { echo "$(date)  $name: no checkpoint, skipped"; continue; }
  mkdir -p "runs_core/$name"
  if [ ! -f "runs_core/$name/attributes.json" ]; then
    echo "$(date)  attributes $name"
    $NICE python attributes.py --ckpt "runs/$name/game.pt" --core --eval_aug both --out "runs_core/$name/attributes.json" --workers "$WORKERS" < /dev/null || echo "$(date)  $name attributes FAILED"
  fi
  case "$name" in
    *simclrb*) if [ ! -f "runs_core/$name/simclr_code.json" ]; then
                 echo "$(date)  code analysis $name"
                 $NICE python simclr_code_analysis.py --run "runs/$name" --out "runs_core/$name/simclr_code.json" --workers "$WORKERS" < /dev/null || echo "$(date)  $name code analysis FAILED"
               fi ;;
  esac
done < "$LIST"
echo "$(date)  simclr eval done: $LIST"
