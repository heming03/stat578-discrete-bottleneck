#!/usr/bin/env bash
# Block E14 chain (2026-11-28): the 30 runs of jobs_s_e14.txt (train_synth_u.py through queue_synth_polite.sh, every training command under the GPU lock; no new run while the other project's CPU timing
# processes exist), then synth14_gate.py.  Marker "gate E14 done" in chain_synth14.log; report runs_core/synth14_report.txt.  Server only.
# Start it with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3):   nohup bash chain_synth14.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth14.log; }
MARK "block E14: queue jobs_s_e14.txt"
OMP_NUM_THREADS=1 TRAINER=train_synth_u.py bash queue_synth_polite.sh jobs_s_e14.txt >> queue_s_e14.log 2>&1
python synth14_gate.py > runs_core/synth14_report.txt 2>&1 && MARK "block E14: gate E14 done" || MARK "block E14: synth14_gate.py FAILED"
