#!/usr/bin/env bash
# Block RS (pilot) chain (2026-12-05): the 10 jobs of jobs_rs.txt (train_game_rs.py through queue_rs_polite.sh: every training and read-out command under the GPU lock with priority low and behind the shared-card
# rules; 6 data workers), then rs_gate.py.  Marker "gate RS done" in chain_rs.log; report runs_core/rs_report.txt.  Server only; start it with exactly one visible GPU, physical GPU 3 (final_ssh.sh sets
# CUDA_VISIBLE_DEVICES=3):   nohup bash chain_rs.sh > /dev/null 2>&1 &     Not started before the GPU driver of the machine works again and the card is free (the queue itself waits for the card).
set -uo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
MARK() { echo "$(date)  $*" >> chain_rs.log; }
MARK "block RS (pilot): queue jobs_rs.txt"
GPU_PRIORITY=low WORKERS=6 bash queue_rs_polite.sh jobs_rs.txt >> queue_rs.log 2>&1
python rs_gate.py > runs_core/rs_report.txt 2>&1 && MARK "block RS: gate RS done" || MARK "block RS: rs_gate.py FAILED"
