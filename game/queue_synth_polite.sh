#!/usr/bin/env bash
# queue_synth_polite.sh (block E10b): queue_synth.sh with one courtesy rule: a new run does not start while the other project's CPU timing processes exist (a read-only look at the
# process list every 10 minutes; nothing of theirs is touched).  Run a list of synthetic-world jobs one after another on the one visible GPU (trainer: train_synth.py, or TRAINER=train_synth_x.py).  Each line of the job file is
#     <run name> <train_synth.py arguments>
# Blank lines and lines starting with # are skipped; a run whose runs_synth/<name>/eval.json exists is skipped, so a whole queue can be relaunched safely.  A run that fails is tried once more.
#     nohup bash queue_synth.sh jobs_s_e1.txt > queue_s_e1.log 2>&1 &       (exactly one visible GPU: CUDA_VISIBLE_DEVICES=<index>)
set -uo pipefail
cd "$(dirname "$0")"
JOBS="${1:?usage: queue_synth.sh <job file>}"
OUT="${OUT:-runs_synth}"
TRAINER="${TRAINER:-train_synth.py}"      # blocks E8-E10 use train_synth_x.py (TRAINER=train_synth_x.py)
NICE="${NICE:-nice -n 19}"
# GPU lock (2026-11-23): every training command waits for the shared lock on GPU 3 (gpu_lock.sh), so that the jobs of different chains never overlap; GPU_LOCK=off runs without it.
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
echo "$(date)  queue $JOBS: $(grep -c -v -E '^\s*(#|$)' "$JOBS") jobs"
while read -r name args; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "$OUT/$name/eval.json" ] && continue
  polite_wait
  echo "$(date)  start $name"
  run "$name" $NICE python $TRAINER $args --out "$OUT/$name" < /dev/null || { echo "$(date)  $name failed, trying once more"; sleep 20; run "$name:retry" $NICE python $TRAINER $args --out "$OUT/$name" < /dev/null || echo "$(date)  $name FAILED"; }
done < "$JOBS"
echo "$(date)  queue done: $JOBS"
