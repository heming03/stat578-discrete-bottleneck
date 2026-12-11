#!/usr/bin/env bash
# Block BW chain (2026-12-03): the 18 runs of jobs_bw.txt (train_game_bs.py through queue_bt_polite.sh: every training and read-out command under the GPU lock with priority low and behind the shared-card
# rules; 6 data workers), then the symbol export bw_export_codes.py (same lock and rules) and bw_gate.py.  Marker "gate BW done" in chain_bw.log; report runs_core/bw_report.txt.  Server only; start it with
# exactly one visible GPU, physical GPU 3 (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3):   nohup bash chain_bw.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
MARK() { echo "$(date)  $*" >> chain_bw.log; }
MARK "block BW: queue jobs_bw.txt"
GPU_PRIORITY=low WORKERS=6 bash queue_bt_polite.sh jobs_bw.txt >> queue_bw.log 2>&1
MARK "block BW: symbol export"
while :; do
  if [ "$(python card_guard.py check)" = 0 ]; then
    GPU_PRIORITY=low bash gpu_lock.sh bw-codes nice -n 19 python card_guard.py -- python bw_export_codes.py >> run_bw_codes.log 2>&1 < /dev/null && break
    rc=$?
    [ "$rc" = 75 ] || { MARK "FAILED bw_export_codes.py (exit $rc)"; break; }
  fi
  sleep 600
done
python bw_gate.py > runs_core/bw_report.txt 2>&1 && MARK "block BW: gate BW done" || MARK "block BW: bw_gate.py FAILED"
