#!/usr/bin/env bash
# queue_rs_polite.sh (block RS, pilot): queue_bt_polite.sh with train_game_rs.py and a second courtesy rule for the shared card, physical GPU 3 (2026-12-01: another user's process has been running on it).
#   (1) no new command while the other project's CPU timing processes exist (as in queue_cb_polite.sh);
#   (2) no command starts unless card_guard.py finds no outside compute process on the card; after any sighting, and before the first command, three checks CARD_STEP seconds (10 minutes) apart must find none;
#   (3) while a command runs, card_guard.py gives the card back if an outside process appears (the run is stopped and later resumed from its last checkpoint, saved every 10 epochs).
# Each line of the job file is   <run name> <train_game_bs.py arguments>   (blank lines and lines starting with # are skipped).  A run whose readouts.json exists is skipped; a run that fails while the card is free is
# tried once more.     GPU_PRIORITY=low WORKERS=6 bash queue_rs_polite.sh jobs_rs.txt >> queue_rs.log 2>&1
set -uo pipefail
cd "$(dirname "$0")"
JOBS="${1:?usage: queue_bt_polite.sh <job file>}"
OUT="${OUT:-runs}"
EPOCHS="${EPOCHS:-100}"
WORKERS="${WORKERS:-6}"
FAST="${FAST:---fast}"
NICE="${NICE-nice -n 19}"
CARD_STEP="${CARD_STEP:-600}"
PY="${PY:-python}"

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

card_free () { [ "$($PY card_guard.py check)" = 0 ]; }
CONTENDED=1
wait_for_card () {
  if [ "$CONTENDED" = 0 ] && card_free; then return 0; fi
  echo "$(date)  card: waiting until three checks $CARD_STEP s apart find no outside process on it"
  local ok=0
  while [ "$ok" -lt 3 ]; do
    if card_free; then ok=$((ok + 1)); else ok=0; fi
    [ "$ok" -ge 3 ] || sleep "$CARD_STEP"
  done
  CONTENDED=0
  echo "$(date)  card: free in three checks, going on"
}

step () {   # step <lock label> <command ...>: one GPU command behind both courtesy rules, under the lock and the guard; returns the command's exit code (75: given back)
  local label="$1"; shift
  polite_wait
  wait_for_card
  run "$label" $NICE $PY card_guard.py -- "$@" < /dev/null
}

attempt () {   # attempt <name> <arguments>
  local name="$1" rc=0; shift
  if [[ " $* " == *" --stop_after_parent "* ]]; then       # a parent: done when its state file exists (no game.pt, no read-outs)
    if [ ! -f "$OUT/$name/parent_e50.pt" ]; then
      step "$name:train" $PY train_game_rs.py --epochs "$EPOCHS" --eval_every 5 --workers "$WORKERS" $FAST --resume "$@" --out "$OUT/$name" || return $?
    fi
    return 0
  fi
  if [ ! -f "$OUT/$name/game.pt" ]; then
    step "$name:train" $PY train_game_rs.py --epochs "$EPOCHS" --eval_every 5 --workers "$WORKERS" $FAST --resume "$@" --out "$OUT/$name" || return $?
  fi
  if [ ! -f "$OUT/$name/readouts.json" ]; then
    step "$name:readouts" $PY readouts.py --ckpt "$OUT/$name/game.pt" --workers "$WORKERS" || return $?
  fi
}

echo "$(date)  queue $JOBS: $(grep -c -v -E '^\s*(#|$)' "$JOBS") jobs, epochs=$EPOCHS fast=[$FAST]"
while read -r name args; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "$OUT/$name/readouts.json" ] && continue
  [ -f "$OUT/$name/parent_e50.pt" ] && [[ " $args " == *" --stop_after_parent "* ]] && continue
  fails=0
  echo "$(date)  start $name"
  while :; do
    attempt "$name" $args
    rc=$?
    [ "$rc" = 0 ] && break
    if [ "$rc" = 75 ] || ! card_free; then      # given back, or failed while someone else is on the card: wait and resume, not counted as a failure
      CONTENDED=1
      echo "$(date)  $name interrupted (exit $rc): the card is shared now; it will resume from its last checkpoint"
      sleep "$CARD_STEP"
      continue
    fi
    fails=$((fails + 1))
    [ "$fails" -ge 2 ] && { echo "$(date)  $name FAILED"; break; }
    echo "$(date)  $name failed (exit $rc), trying once more"
    sleep "${RETRY_WAIT:-60}"
  done
done < "$JOBS"
echo "$(date)  queue done: $JOBS"
