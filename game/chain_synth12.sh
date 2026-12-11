#!/usr/bin/env bash
# Block E12 chain (2026-11-28): the 60 runs of jobs_s_e12.txt (train_synth_u.py through queue_synth_polite.sh, every training command under the GPU lock; no new run while the other project's CPU timing
# processes exist), then synth12_gate.py.  Marker "gate E12 done" in chain_synth12.log; report runs_core/synth12_report.txt.  Server only.
# Start it with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3):   nohup bash chain_synth12.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth12.log; }
MARK "block E12: queue jobs_s_e12.txt"
OMP_NUM_THREADS=1 TRAINER=train_synth_u.py bash queue_synth_polite.sh jobs_s_e12.txt >> queue_s_e12.log 2>&1
python synth12_gate.py > runs_core/synth12_report.txt 2>&1 && MARK "block E12: gate E12 done" || MARK "block E12: synth12_gate.py FAILED"
