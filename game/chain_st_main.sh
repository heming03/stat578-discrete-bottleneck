#!/usr/bin/env bash
# Block ST, the three steps that chain_st.sh could not run (2026-11-28): the main-sweep step failed with KeyError 'head' while rebuilding the initial model (epoch 0) of a main-sweep run, whose stored arguments
# predate the option.  The analysis plan asks only for the FINAL checkpoints of the main sweep (epoch 0 was an addition of mine in chain_st.sh), and the older trainer that built those initial weights is not
# available anyway, so the rerun is final-only with stability_audit.py unchanged; then the two between-seed floors of the main sweep.  Same courtesy wait and GPU lock as chain_st.sh.  Marker "ST main done".
set -uo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
MARK() { echo "$(date)  $*" >> chain_st.log; }

TIMING='run_idle\.sh|timing_idle_watch\.py|timing_idle_gate\.py|timing_simulation\.py|paper_support_timing\.py'
polite_wait () {
  local said=0
  while ps -eo args= | grep -E "$TIMING" | grep -v grep > /dev/null; do
    [ "$said" = 1 ] || MARK "waiting: CPU timing processes of the other project are running (checked every 10 minutes)"
    said=1
    sleep 600
  done
  [ "$said" = 0 ] || MARK "resuming: no timing processes of the other project"
}

step () {      # step <label> <stability_audit.py arguments>   (one GPU step)
  local label="$1"; shift
  polite_wait
  MARK "start $label"
  if GPU_PRIORITY=low bash gpu_lock.sh "st:$label" nice -n 19 python stability_audit.py "$@" >> run_st.log 2>&1 < /dev/null; then MARK "done $label"; else MARK "FAILED $label"; fi
}

seeds5 () { local p="$1" s out=""; for s in 0 1 2 3 4; do out="$out ${p}_s$s"; done; echo "$out"; }

MARK "ST main rerun started"
step main-final run $(seeds5 V128) $(seeds5 crop_V128) --epochs final
step floors-main_full floors main_full $(seeds5 V128)
step floors-main_crop floors main_crop $(seeds5 crop_V128)
MARK "ST main done"
