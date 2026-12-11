#!/usr/bin/env bash
# Block E11 chain (2026-11-27): the 70 runs of jobs_s_e11.txt (train_synth_x.py through queue_synth_polite.sh, every training command under the GPU lock; no new run while the other project's CPU timing processes
# exist), then synth11_gate.py.  Marker "gate E11 done" in chain_synth11.log; report runs_core/synth11_report.txt.  Server only.  Started by hand after block CB has been judged and the checkpoint audit has run.
# Start it with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3).
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth11.log; }
MARK "block E11: queue jobs_s_e11.txt"
OMP_NUM_THREADS=1 TRAINER=train_synth_x.py bash queue_synth_polite.sh jobs_s_e11.txt >> queue_s_e11.log 2>&1
python synth11_gate.py > runs_core/synth11_report.txt 2>&1 && MARK "block E11: gate E11 done" || MARK "block E11: synth11_gate.py FAILED"
