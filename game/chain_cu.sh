#!/usr/bin/env bash
# Block CU chain (2026-11-24): waits for chain_wave5.sh (block K100), then the 13 runs of jobs_cu.txt (train_game_curr.py through queue_curr.sh, every training and read-out command under the GPU lock with priority low,
# like the other CIFAR queues), then cu_gate.py.  Marker "gate CU done" in chain_cu.log; report runs_core/cu_report.txt.  Server only; start it with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3).
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_cu.log; }
MARK "block CU: waiting for chain_wave5.sh"
while pgrep -f "bash chain_wave5.sh" > /dev/null; do sleep 60; done
MARK "block CU: queue jobs_cu.txt"
GPU_PRIORITY=low bash queue_curr.sh jobs_cu.txt >> queue_cu.log 2>&1
python cu_gate.py > runs_core/cu_report.txt 2>&1 && MARK "block CU: gate CU done" || MARK "block CU: cu_gate.py FAILED"
