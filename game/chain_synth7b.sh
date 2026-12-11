#!/usr/bin/env bash
# Block E7b chain (2026-11-24): the 40 runs of jobs_s_e7b.txt (train_synth_x.py through queue_synth.sh, every training command under the GPU lock), then synth7b_gate.py.
# Marker "gate E7b done" in chain_synth7b.log; report runs_core/synth7b_report.txt.  Server only.  Start it with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3).
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth7b.log; }
MARK "block E7b: waiting for chain_synth9b.sh"
while pgrep -f "bash chain_synth9b.sh" > /dev/null; do sleep 60; done
MARK "block E7b: queue jobs_s_e7b.txt"
OMP_NUM_THREADS=3 TRAINER=train_synth_x.py bash queue_synth.sh jobs_s_e7b.txt >> queue_s_e7b.log 2>&1
python synth7b_gate.py > runs_core/synth7b_report.txt 2>&1 && MARK "block E7b: gate E7b done" || MARK "block E7b: synth7b_gate.py FAILED"
