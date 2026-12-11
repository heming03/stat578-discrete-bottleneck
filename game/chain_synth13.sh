#!/usr/bin/env bash
# Block E13 chain (2026-11-28): the 20 runs of jobs_s_e13.txt (train_synth_u.py through queue_synth_polite.sh, every training command under the GPU lock; no new run while the other project's CPU timing
# processes exist), then synth13_gate.py.  Marker "gate E13 done" in chain_synth13.log; report runs_core/synth13_report.txt.  Server only.
# Start it with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3):   nohup bash chain_synth13.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth13.log; }
MARK "block E13: queue jobs_s_e13.txt"
OMP_NUM_THREADS=1 TRAINER=train_synth_u.py bash queue_synth_polite.sh jobs_s_e13.txt >> queue_s_e13.log 2>&1
python synth13_gate.py > runs_core/synth13_report.txt 2>&1 && MARK "block E13: gate E13 done" || MARK "block E13: synth13_gate.py FAILED"
