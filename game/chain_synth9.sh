#!/usr/bin/env bash
# Block E9 chain (2026-11-23): waits for chain_synth8.sh (block E8), then the 60 runs of jobs_s_e9.txt (train_synth_x.py through queue_synth.sh, every training command under the GPU lock), then synth9_gate.py.
# Marker "gate E9 done" in chain_synth9.log; report runs_core/synth9_report.txt.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth9.log; }
MARK "block E9: waiting for chain_synth8.sh"
while pgrep -f "bash chain_synth8.sh" > /dev/null; do sleep 60; done
MARK "block E9: queue jobs_s_e9.txt"
OMP_NUM_THREADS=3 TRAINER=train_synth_x.py bash queue_synth.sh jobs_s_e9.txt >> queue_s_e9.log 2>&1
python synth9_gate.py > runs_core/synth9_report.txt 2>&1 && MARK "block E9: gate E9 done" || MARK "block E9: synth9_gate.py FAILED"
