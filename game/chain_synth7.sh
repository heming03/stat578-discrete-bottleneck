#!/usr/bin/env bash
# Block E7 chain (2026-11-23): waits for chain_synth9.sh (block E9, which waits for E8), then the 230 runs of jobs_s_e7.txt (train_synth_x.py through queue_synth.sh, every training command under the GPU lock),
# then synth7_gate.py.  Marker "gate E7 done" in chain_synth7.log; report runs_core/synth7_report.txt.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth7.log; }
MARK "block E7: waiting for chain_synth9.sh"
while pgrep -f "bash chain_synth9.sh" > /dev/null; do sleep 60; done
MARK "block E7: queue jobs_s_e7.txt"
OMP_NUM_THREADS=3 TRAINER=train_synth_x.py bash queue_synth.sh jobs_s_e7.txt >> queue_s_e7.log 2>&1
python synth7_gate.py > runs_core/synth7_report.txt 2>&1 && MARK "block E7: gate E7 done" || MARK "block E7: synth7_gate.py FAILED"
