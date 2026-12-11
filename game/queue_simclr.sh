#!/usr/bin/env bash
# Like queue.sh, for SimCLR runs (train_simclr.py).  Each line of the job file is
#     <run name> <train_simclr.py arguments>
# A run whose readouts.json exists is skipped and an interrupted run resumes from its last checkpoint.
#     CUDA_VISIBLE_DEVICES=3 nohup bash queue_simclr.sh jobs_c2.txt > queue_c2.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
JOBS="${1:?usage: queue_simclr.sh <job file>}"
OUT="${OUT:-runs}"
EPOCHS="${EPOCHS:-100}"
WORKERS="${WORKERS:-10}"
FAST="${FAST:---fast}"
NICE="${NICE:-nice -n 19}"

# GPU lock (2026-11-23): every training and read-out command waits for the shared lock on GPU 3 (gpu_lock.sh), so that the jobs of different chains never overlap; GPU_LOCK=off runs without it.
run () { local label="$1"; shift; if [ "${GPU_LOCK:-on}" = off ]; then "$@"; else bash gpu_lock.sh "$label" "$@"; fi; }

attempt () {   # attempt <name> <arguments>
  local name="$1"; shift
  if [ ! -f "$OUT/$name/game.pt" ]; then
    run "$name:train" $NICE python train_simclr.py --epochs "$EPOCHS" --workers "$WORKERS" $FAST --resume "$@" --out "$OUT/$name" < /dev/null || return 1
  fi
  if [ ! -f "$OUT/$name/readouts.json" ]; then
    run "$name:readouts" $NICE python readouts.py --ckpt "$OUT/$name/game.pt" --workers "$WORKERS" < /dev/null || return 1
  fi
}

echo "$(date)  queue $JOBS: $(grep -c -v -E '^\s*(#|$)' "$JOBS") jobs, epochs=$EPOCHS fast=[$FAST]"
while read -r name args; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "$OUT/$name/readouts.json" ] && continue
  echo "$(date)  start $name"
  attempt "$name" $args || { echo "$(date)  $name failed, trying once more"; sleep 60; attempt "$name" $args || echo "$(date)  $name FAILED"; }
done < "$JOBS"
echo "$(date)  queue done: $JOBS"
