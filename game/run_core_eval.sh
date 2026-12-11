#!/usr/bin/env bash
# Validated core evaluation (attributes.py --core --eval_aug both) of the runs named in a list file, into runs_core/<name>/attributes.json.
#     CUDA_VISIBLE_DEVICES=3 nohup bash run_core_eval.sh core_names.txt > core_eval.log 2>&1 < /dev/null &
# A run whose output exists is skipped.  floor_s<k> = the untrained backbones of seed k.  One process at a time, nice 19.
set -uo pipefail
cd "$(dirname "$0")"
LIST="${1:?usage: run_core_eval.sh <list file>}"
OUT="${OUT:-runs_core}"; WORKERS="${WORKERS:-8}"; NICE="${NICE:-nice -n 19}"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  dest="$OUT/$name/attributes.json"
  [ -f "$dest" ] && continue
  mkdir -p "$OUT/$name"
  echo "$(date)  core eval $name"
  case "$name" in
    floor_s*) $NICE python attributes.py --untrained --seed "${name#floor_s}" --core --out "$dest" --workers "$WORKERS" < /dev/null || echo "$(date)  $name FAILED" ;;
    *)        if [ -f "runs/$name/game.pt" ]; then
                $NICE python attributes.py --ckpt "runs/$name/game.pt" --core --eval_aug "${EVAL_AUG:-both}" --out "$dest" --workers "$WORKERS" < /dev/null || echo "$(date)  $name FAILED"
              else echo "$(date)  $name: no checkpoint yet, skipped"; fi ;;
  esac
done < "$LIST"
echo "$(date)  core eval done: $LIST"
