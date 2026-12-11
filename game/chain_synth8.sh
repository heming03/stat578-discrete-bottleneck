#!/usr/bin/env bash
# Block E8 chain (2026-11-23): the 105 runs of jobs_s_e8.txt (train_synth_x.py through queue_synth.sh, every training command under the GPU lock), then synth8_gate.py.
# Marker "gate E8 done" in chain_synth8.log; report runs_core/synth8_report.txt.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth8.log; }
MARK "block E8: queue jobs_s_e8.txt"
OMP_NUM_THREADS=3 TRAINER=train_synth_x.py bash queue_synth.sh jobs_s_e8.txt >> queue_s_e8.log 2>&1
python synth8_gate.py > runs_core/synth8_report.txt 2>&1 && MARK "block E8: gate E8 done" || MARK "block E8: synth8_gate.py FAILED"
