#!/usr/bin/env bash
# Block E10b chain (2026-11-27): the 65 runs of jobs_s_e10b.txt (train_synth_r.py through queue_synth_polite.sh, every training command under the GPU lock with priority high, so that the block runs between the CIFAR
# runs of block CUb; no new run while the other project's CPU timing processes exist), then synth10b_gate.py.  Marker "gate E10b done" in chain_synth10b.log; report runs_core/synth10b_report.txt.  Server only.
# Start it with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3).
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth10b.log; }
MARK "block E10b: queue jobs_s_e10b.txt"
OMP_NUM_THREADS=1 TRAINER=train_synth_r.py bash queue_synth_polite.sh jobs_s_e10b.txt >> queue_s_e10b.log 2>&1
python synth10b_gate.py > runs_core/synth10b_report.txt 2>&1 && MARK "block E10b: gate E10b done" || MARK "block E10b: synth10b_gate.py FAILED"
