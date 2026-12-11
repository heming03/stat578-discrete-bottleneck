#!/usr/bin/env bash
# GPU 3 lock (introduced 2026-11-23, after the project's CIFAR, SimCLR and synthetic chains were found running at the same time on the one GPU).
#     bash gpu_lock.sh <label> <command ...>
# Runs <command> while holding an exclusive flock on gpu3.lock, so that the jobs of different chains that use it never overlap on the GPU; the lock is released when the command ends or its process dies.
# One line per job is appended to gpu3_lock_log.csv: label, wrapper pid, requested, acquired, released (UTC epoch seconds), exit code, priority.  GPU_LOCKFILE, GPU_LOCK_LOG, GPU_HIGHFILE and GPU_LASTHIGH override the paths (tests).
# PRIORITY: a job of priority low does not start while a job of priority high is registered (waiting or running) or was registered in the last GPU_GRACE seconds (default 300): the short synthetic runs of consecutive
# blocks are not held up for an hour by one long CIFAR run that slips into the gap between two of them.  A low job that has started is never interrupted.  The lock guards the ORDER of jobs only: it changes no result.
# The priority is GPU_PRIORITY if that is set; otherwise it follows the command: train_game.py, train_simclr.py and readouts.py (the long CIFAR jobs of queue.sh and queue_simclr.sh) are low, everything else is high.
# CORRECTION (2026-11-23 06:50 UTC): until this version the default was high for every command, and the comment here said the CIFAR queues set low although neither queue script did; two OPT runs (77 min each) therefore
# took the lock ahead of the synthetic block E8 and delayed it by 2.6 h.  The order of jobs changed, no result did.
# Jobs started before this date (blocks DR, F2 and the E7 pilot) do not use it; occupancy_ledger.py counts the device time of both kinds once.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCKFILE="${GPU_LOCKFILE:-$HERE/gpu3.lock}"
LOG="${GPU_LOCK_LOG:-$HERE/gpu3_lock_log.csv}"
HIGH="${GPU_HIGHFILE:-$HERE/gpu3.high}"
LASTHIGH="${GPU_LASTHIGH:-$HERE/gpu3.last_high}"
GRACE="${GPU_GRACE:-300}"
label="${1:?usage: gpu_lock.sh <label> <command ...>}"; shift
[ "$#" -ge 1 ] || { echo "gpu_lock.sh: no command given" >&2; exit 2; }
PRIO="${GPU_PRIORITY:-}"
if [ -z "$PRIO" ]; then
  case " $* " in
    *" train_game.py "*|*" train_simclr.py "*|*" readouts.py "*) PRIO=low ;;
    *) PRIO=high ;;
  esac
fi
label="${label//,/_}"       # the log is a csv file: no comma in a label
req=$(date -u +%s)
if [ "$PRIO" = low ]; then
  while :; do
    now=$(date -u +%s); last=$(stat -c %Y "$LASTHIGH" 2>/dev/null || echo 0)
    if ( flock -n -x 7 ) 7>>"$HIGH" && [ $((now - last)) -ge "$GRACE" ]; then break; fi
    sleep 10
  done
else
  exec 8>>"$HIGH"; flock -s 8       # registered as a waiting or running high-priority job until this wrapper (and its command) ends
  touch "$LASTHIGH"
fi
exec 9>>"$LOCKFILE"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ)  $label: waiting for the GPU lock" >&2
  flock -x 9
fi
acq=$(date -u +%s)
"$@"
rc=$?
rel=$(date -u +%s)
[ "$PRIO" = low ] || touch "$LASTHIGH"
[ -s "$LOG" ] || echo "label,pid,requested,acquired,released,exit_code,priority" >> "$LOG"
echo "$label,$$,$req,$acq,$rel,$rc,$PRIO" >> "$LOG"
exit $rc
