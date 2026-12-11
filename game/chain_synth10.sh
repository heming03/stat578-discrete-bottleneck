#!/usr/bin/env bash
# Block E10 chain (2026-11-26): the 70 runs of jobs_s_e10.txt (train_synth_r.py through queue_synth.sh, every training command under the GPU lock), then synth10_gate.py.
# Marker "gate E10 done" in chain_synth10.log; report runs_core/synth10_report.txt.  Server only.  Start it with exactly one visible GPU (final_ssh.sh sets CUDA_VISIBLE_DEVICES=3).
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth10.log; }
MARK "block E10: queue jobs_s_e10.txt"
OMP_NUM_THREADS=1 TRAINER=train_synth_r.py bash queue_synth.sh jobs_s_e10.txt >> queue_s_e10.log 2>&1
python synth10_gate.py > runs_core/synth10_report.txt 2>&1 && MARK "block E10: gate E10 done" || MARK "block E10: synth10_gate.py FAILED"
