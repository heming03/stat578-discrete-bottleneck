#!/usr/bin/env bash
# Block BT chain (2026-12-01): the 20 runs of jobs_bt.txt (train_game_bs.py through queue_bt_polite.sh: every training and read-out command under the GPU lock with priority low and behind the shared-card
# rules; 6 data workers), then the symbol export bt_export_codes.py (same lock and rules) and bt_gate.py.  Marker "gate BT done" in chain_bt.log; report runs_core/bt_report.txt.  Server only; start it with
# exactly one visible GPU, physical GPU 3 (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3):   nohup bash chain_bt.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
MARK() { echo "$(date)  $*" >> chain_bt.log; }
MARK "block BT: queue jobs_bt.txt"
GPU_PRIORITY=low WORKERS=6 bash queue_bt_polite.sh jobs_bt.txt >> queue_bt.log 2>&1
MARK "block BT: symbol export"
while :; do
  if [ "$(python card_guard.py check)" = 0 ]; then
    GPU_PRIORITY=low bash gpu_lock.sh bt-codes nice -n 19 python card_guard.py -- python bt_export_codes.py >> run_bt_codes.log 2>&1 < /dev/null && break
    rc=$?
    [ "$rc" = 75 ] || { MARK "FAILED bt_export_codes.py (exit $rc)"; break; }
  fi
  sleep 600
done
python bt_gate.py > runs_core/bt_report.txt 2>&1 && MARK "block BT: gate BT done" || MARK "block BT: bt_gate.py FAILED"
