#!/usr/bin/env bash
# Block E1 (synthetic factorised world; MECHANISM_EXPERIMENTS.md): the 132 confirmatory runs, then synth_gate.py (marker "gate E1 done" in chain_synth.log).
# Runs beside the CIFAR master chain on GPU 3 (small runs, nice 19, one at a time); the probes run on the CPU with 3 threads.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth.log; }
MARK "block E1: queue jobs_s_e1.txt"
OMP_NUM_THREADS=3 bash queue_synth.sh jobs_s_e1.txt >> queue_s_e1.log 2>&1
python synth_gate.py > runs_core/synth_report.txt 2>&1 && MARK "block E1: gate E1 done" || MARK "block E1: synth_gate.py FAILED"
