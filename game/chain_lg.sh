#!/usr/bin/env bash
# Block LG chain (2026-11-28): waits for chain_synth11.sh (block E11), then the 20 restart-curriculum runs (jobs_lg_curr.txt, queue_curr_polite.sh) and the 9 constant-policy runs (jobs_lg_const.txt,
# queue_cb_polite.sh), every training and read-out command under the GPU lock with priority low and 6 data workers; then the checkpoint audit of every run at its snapshots, the between-seed floors, the
# snapshot pairs (CPU) and lg_gate.py.  No GPU step starts while the other project's CPU timing processes exist.  Marker "gate LG done" in chain_lg.log; report runs_core/lg_report.txt.  Server only; start
# it with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3):   nohup bash chain_lg.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
MARK() { echo "$(date)  $*" >> chain_lg.log; }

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

MARK "block LG: waiting for chain_synth11.sh"
while pgrep -f "bash chain_synth11[.]sh" > /dev/null; do sleep 60; done
MARK "block LG: queue jobs_lg_curr.txt"
GPU_PRIORITY=low WORKERS=6 bash queue_curr_polite.sh jobs_lg_curr.txt >> queue_lg.log 2>&1
MARK "block LG: queue jobs_lg_const.txt"
GPU_PRIORITY=low WORKERS=6 bash queue_cb_polite.sh jobs_lg_const.txt >> queue_lg.log 2>&1

RUNS=$(grep -h -v '^#' jobs_lg_curr.txt jobs_lg_const.txt | awk '{print $1}')
SNAP=0,4,10,25,26,40,49,50,51,52,55,60,75,76,90,98,99,final
MARK "block LG: audit"
for r in $RUNS; do
  [ -f "runs_core/stability/$r.json" ] && continue
  polite_wait
  GPU_PRIORITY=low bash gpu_lock.sh "lg-audit:$r" nice -n 19 python stability_audit.py run "$r" --epochs "$SNAP" >> run_lg_audit.log 2>&1 < /dev/null || MARK "FAILED audit $r"
done
MARK "block LG: floors"
for a in FFr CCr FCr CFr; do
  polite_wait
  GPU_PRIORITY=low bash gpu_lock.sh "lg-floors:$a" nice -n 19 python stability_audit.py floors "lg_$a" lg_V128_${a}_s5 lg_V128_${a}_s6 lg_V128_${a}_s7 lg_V128_${a}_s8 lg_V128_${a}_s9 >> run_lg_audit.log 2>&1 < /dev/null || MARK "FAILED floors $a"
done
for a in FF CC full_b0.3; do
  polite_wait
  GPU_PRIORITY=low bash gpu_lock.sh "lg-floors:$a" nice -n 19 python stability_audit.py floors "lg_$a" lg_V128_${a}_s0 lg_V128_${a}_s1 lg_V128_${a}_s2 >> run_lg_audit.log 2>&1 < /dev/null || MARK "FAILED floors $a"
done
MARK "block LG: snapshot pairs"
polite_wait
nice -n 19 python lg_pairs.py $RUNS >> run_lg_audit.log 2>&1 < /dev/null || MARK "FAILED lg_pairs.py"
python lg_gate.py > runs_core/lg_report.txt 2>&1 && MARK "block LG: gate LG done" || MARK "block LG: lg_gate.py FAILED"
