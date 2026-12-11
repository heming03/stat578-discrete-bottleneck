#!/usr/bin/env bash
# Block F evaluation: tag_analysis.py for every checkpoint named in a list file -> runs_core/<name>/tag.json (word and tag information, tag probes).
#     CUDA_VISIBLE_DEVICES=3 nohup bash run_tag_eval.sh names_f1.txt > tag_eval_f1.log 2>&1 < /dev/null &
# A run whose output exists is skipped.  One process at a time, nice 19.
set -uo pipefail
cd "$(dirname "$0")"
LIST="${1:?usage: run_tag_eval.sh <list file>}"
WORKERS="${WORKERS:-8}"; NICE="${NICE:-nice -n 19}"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  dest="runs_core/$name/tag.json"
  [ -f "$dest" ] && continue
  if [ -f "runs/$name/game.pt" ]; then
    echo "$(date)  tag eval $name"
    mkdir -p "runs_core/$name"
    $NICE python tag_analysis.py --ckpt "runs/$name/game.pt" --out "$dest" --workers "$WORKERS" < /dev/null || echo "$(date)  $name FAILED"
  else
    echo "$(date)  $name: no checkpoint, skipped"
  fi
done < "$LIST"
echo "$(date)  tag eval done: $LIST"
