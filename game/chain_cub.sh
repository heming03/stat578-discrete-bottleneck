#!/usr/bin/env bash
# Block CUb chain (2026-11-27): waits for chain_synth10.sh (block E10), then the 20 runs of jobs_cub.txt (train_game_curr2.py through queue_curr_polite.sh, every training and read-out command under the GPU lock with
# priority low; 6 data workers; no new run while the other project's CPU timing processes exist), then cub_gate.py.  Marker "gate CUb done" in chain_cub.log; report runs_core/cub_report.txt.  Server only; start it
# with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3).
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_cub.log; }
MARK "block CUb: waiting for chain_synth10.sh"
while pgrep -f "bash chain_synth10.sh" > /dev/null; do sleep 60; done
MARK "block CUb: queue jobs_cub.txt"
GPU_PRIORITY=low WORKERS=6 bash queue_curr_polite.sh jobs_cub.txt >> queue_cub.log 2>&1
python cub_gate.py > runs_core/cub_report.txt 2>&1 && MARK "block CUb: gate CUb done" || MARK "block CUb: cub_gate.py FAILED"
