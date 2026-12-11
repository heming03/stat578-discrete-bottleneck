#!/usr/bin/env bash
# queue_curr_polite.sh (block CUb): queue_curr.sh with train_game_curr2.py and one courtesy rule: a new run does not start while the other project's CPU timing processes exist (a read-only look at the
# process list every 10 minutes; nothing of theirs is touched).  Run a list of jobs one after another on the one visible GPU.  Each line of the job file is
#     <run name> <train_game_curr2.py arguments>
# Blank lines and lines starting with # are skipped.  {RECIPE} in a line is replaced by the contents of recipe.txt
# (the symbol recipe of the main sweep).  A run whose readouts.json exists is skipped and an interrupted run resumes
# from its last checkpoint, so a whole queue can be relaunched safely.  A run that fails is tried once more.
#     nohup bash queue.sh jobs_b1.txt > queue_b1.log 2>&1 &       (exactly one visible GPU: CUDA_VISIBLE_DEVICES=<index>)
set -uo pipefail
cd "$(dirname "$0")"
JOBS="${1:?usage: queue.sh <job file>}"
OUT="${OUT:-runs}"
EPOCHS="${EPOCHS:-100}"
WORKERS="${WORKERS:-10}"
FAST="${FAST:---fast}"
NICE="${NICE:-nice -n 19}"
RECIPE="$(cat "${RECIPE_FILE:-recipe.txt}")"

# GPU lock (2026-11-23): every training and read-out command waits for the shared lock on GPU 3 (gpu_lock.sh), so that the jobs of different chains never overlap; GPU_LOCK=off runs without it.
run () { local label="$1"; shift; if [ "${GPU_LOCK:-on}" = off ]; then "$@"; else bash gpu_lock.sh "$label" "$@"; fi; }

TIMING='run_idle\.sh|timing_idle_watch\.py|timing_idle_gate\.py|timing_simulation\.py|paper_support_timing\.py'
polite_wait () {
  local said=0
  while ps -eo args= | grep -E "$TIMING" | grep -v grep > /dev/null; do
    [ "$said" = 1 ] || echo "$(date)  waiting: CPU timing processes of the other project are running (checked every 10 minutes)"
    said=1
    sleep 600
  done
  [ "$said" = 0 ] || echo "$(date)  resuming: no timing processes of the other project"
}

attempt () {   # attempt <name> <arguments>
  local name="$1"; shift
  if [ ! -f "$OUT/$name/game.pt" ]; then
    run "$name:train" $NICE python train_game_curr2.py --epochs "$EPOCHS" --eval_every 5 --workers "$WORKERS" $FAST --resume "$@" --out "$OUT/$name" < /dev/null || return 1
  fi
  if [ ! -f "$OUT/$name/readouts.json" ]; then
    run "$name:readouts" $NICE python readouts.py --ckpt "$OUT/$name/game.pt" --workers "$WORKERS" < /dev/null || return 1
  fi
}

echo "$(date)  queue $JOBS: $(grep -c -v -E '^\s*(#|$)' "$JOBS") jobs, epochs=$EPOCHS fast=[$FAST]"
while read -r name args; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "$OUT/$name/readouts.json" ] && continue
  args="${args//\{RECIPE\}/$RECIPE}"
  polite_wait
  echo "$(date)  start $name"
  attempt "$name" $args || { echo "$(date)  $name failed, trying once more"; sleep 60; attempt "$name" $args || echo "$(date)  $name FAILED"; }
done < "$JOBS"
echo "$(date)  queue done: $JOBS"
