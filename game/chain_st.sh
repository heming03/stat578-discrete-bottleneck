#!/usr/bin/env bash
# Block ST chain (2026-11-28): the checkpoint stability audit, EXPLORATORY (analysis plan in report/REPORT_NOTES.md, frozen 2026-11-27 before any stability number; code stability_audit.py and
# stability_lib.py).  Steps run one after another; every GPU step waits for the shared lock on GPU 3 (gpu_lock.sh, priority low) and no step starts while the other project's CPU timing processes exist.
# A failed step is marked and the chain goes on (the runs are independent; a floors step needs its runs).  Marker "ST chain done" in chain_st.log; output runs_core/stability/.  Server only; start it with
# exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3):   nohup bash chain_st.sh > /dev/null 2>&1 &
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

MARK "ST chain started"
polite_wait
MARK "start panel"
if nice -n 19 python stability_audit.py panel >> run_st.log 2>&1 < /dev/null; then MARK "done panel"; else MARK "FAILED panel"; exit 1; fi

OPT=""
for a in V128_full V128_crop cont_full cont_crop V128relaxed_full; do OPT="$OPT opt_${a}_s0 opt_${a}_s1"; done
step opt run $OPT --epochs 0,20,50,100,final
step main run $(seeds5 V128) $(seeds5 crop_V128) --epochs 0,final
step cu run $(seeds5 cu_V128_FC) $(seeds5 cu_V128_CF) --epochs final
step cub run $(seeds5 cub_V128_FFr) $(seeds5 cub_V128_CCr) $(seeds5 cub_V128_FCr) $(seeds5 cub_V128_CFr) --epochs final
step cb run $(seeds5 cb_V128_full_b0.1) $(seeds5 cb_V128_crop_b0.1) $(seeds5 cb_V128_full_b0.3) $(seeds5 cb_V128_crop_b0.3) --epochs final

for a in V128_full V128_crop cont_full cont_crop V128relaxed_full; do step "floors-opt_$a" floors "opt_$a" "opt_${a}_s0" "opt_${a}_s1"; done
step floors-main_full floors main_full $(seeds5 V128)
step floors-main_crop floors main_crop $(seeds5 crop_V128)
for a in cu_V128_FC cu_V128_CF cub_V128_FFr cub_V128_CCr cub_V128_FCr cub_V128_CFr cb_V128_full_b0.1 cb_V128_crop_b0.1 cb_V128_full_b0.3 cb_V128_crop_b0.3; do
  step "floors-$a" floors "$a" $(seeds5 "$a")
done
MARK "ST chain done"
