#!/usr/bin/env bash
# Like queue.sh, for population runs (train_population.py).  Each line of the job file is
#     <run name> <train_population.py arguments>
# A run whose agents all have readouts.json is skipped; an interrupted run resumes from its last checkpoint.  {RECIPE} as in queue.sh.
#     CUDA_VISIBLE_DEVICES=3 nohup bash queue_pop.sh jobs_p1.txt > queue_p1.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
JOBS="${1:?usage: queue_pop.sh <job file>}"
OUT="${OUT:-runs}"; EPOCHS="${EPOCHS:-100}"; WORKERS="${WORKERS:-10}"; FAST="${FAST:---fast}"; NICE="${NICE:-nice -n 19}"
RECIPE="$(cat "${RECIPE_FILE:-recipe.txt}")"
done_run () { local n="$1" k; for k in 0 1 2; do [ -f "$OUT/$n/agent$k/readouts.json" ] || return 1; done; return 0; }
attempt () {
  local name="$1"; shift
  if [ ! -f "$OUT/$name/agent2/game.pt" ]; then
    $NICE python train_population.py --epochs "$EPOCHS" --eval_every 5 --workers "$WORKERS" $FAST --resume "$@" --out "$OUT/$name" < /dev/null || return 1
  fi
  for k in 0 1 2; do
    [ -f "$OUT/$name/agent$k/readouts.json" ] || $NICE python readouts.py --ckpt "$OUT/$name/agent$k/game.pt" --workers "$WORKERS" < /dev/null || return 1
  done
}
echo "$(date)  queue $JOBS: $(grep -c -v -E '^\s*(#|$)' "$JOBS") jobs, epochs=$EPOCHS fast=[$FAST]"
while read -r name args; do
  case "$name" in ""|\#*) continue ;; esac
  done_run "$name" && continue
  args="${args//\{RECIPE\}/$RECIPE}"
  echo "$(date)  start $name"
  attempt "$name" $args || { echo "$(date)  $name failed, trying once more"; sleep 60; attempt "$name" $args || echo "$(date)  $name FAILED"; }
done < "$JOBS"
echo "$(date)  queue done: $JOBS"
