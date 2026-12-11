#!/usr/bin/env bash
# Block E8b chain (2026-11-23): waits for chain_synth8.sh (block E8), then the 30 runs of jobs_s_e8b.txt (train_synth_x.py through queue_synth.sh, every training command under the GPU lock), then synth8b_gate.py.
# Marker "gate E8b done" in chain_synth8b.log; report runs_core/synth8b_report.txt.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth8b.log; }
MARK "block E8b: waiting for chain_synth8.sh"
while pgrep -f "bash chain_synth8.sh" > /dev/null; do sleep 60; done
MARK "block E8b: queue jobs_s_e8b.txt"
OMP_NUM_THREADS=3 TRAINER=train_synth_x.py bash queue_synth.sh jobs_s_e8b.txt >> queue_s_e8b.log 2>&1
python synth8b_gate.py > runs_core/synth8b_report.txt 2>&1 && MARK "block E8b: gate E8b done" || MARK "block E8b: synth8b_gate.py FAILED"
