#!/usr/bin/env bash
# Block E9b chain (2026-11-24): the 40 runs of jobs_s_e9b.txt (train_synth_y.py through queue_synth.sh, every training command under the GPU lock), then synth9b_gate.py.
# Marker "gate E9b done" in chain_synth9b.log; report runs_core/synth9b_report.txt.  Server only.  Start it with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3).
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth9b.log; }
MARK "block E9b: queue jobs_s_e9b.txt"
OMP_NUM_THREADS=3 TRAINER=train_synth_y.py bash queue_synth.sh jobs_s_e9b.txt >> queue_s_e9b.log 2>&1
python synth9b_gate.py > runs_core/synth9b_report.txt 2>&1 && MARK "block E9b: gate E9b done" || MARK "block E9b: synth9b_gate.py FAILED"
