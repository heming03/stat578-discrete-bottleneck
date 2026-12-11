#!/usr/bin/env bash
# Block CB chain (2026-11-27): waits for chain_cub.sh (block CUb), then the 20 runs of jobs_cb.txt (train_game.py through queue_cb_polite.sh, every training and read-out command under the GPU lock with priority low;
# 6 data workers; no new run while the other project's CPU timing processes exist), then cb_gate.py.  Marker "gate CB done" in chain_cb.log; report runs_core/cb_report.txt.  Server only; start it with exactly one
# visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3).
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_cb.log; }
MARK "block CB: waiting for chain_cub.sh"
while pgrep -f "bash chain_cub[.]sh" > /dev/null; do sleep 60; done
MARK "block CB: queue jobs_cb.txt"
GPU_PRIORITY=low WORKERS=6 bash queue_cb_polite.sh jobs_cb.txt >> queue_cb.log 2>&1
python cb_gate.py > runs_core/cb_report.txt 2>&1 && MARK "block CB: gate CB done" || MARK "block CB: cb_gate.py FAILED"
