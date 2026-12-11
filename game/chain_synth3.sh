#!/usr/bin/env bash
# Block E3 (a perfectly shared class factor; the duration of the early commitment; MECHANISM_EXPERIMENTS.md): the 50 runs of jobs_s_e3.txt, then synth3_gate.py (marker "gate E3 done" in chain_synth3.log).
# Start it after block E2's gate has run (it reads runs_synth/accessibility_e2.json).  Runs beside the CIFAR master chain on GPU 3 (small runs, nice 19, one at a time); probes on the CPU with 3 threads.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth3.log; }
MARK "block E3: queue jobs_s_e3.txt"
OMP_NUM_THREADS=3 bash queue_synth.sh jobs_s_e3.txt >> queue_s_e3.log 2>&1
python synth3_gate.py > runs_core/synth3_report.txt 2>&1 && MARK "block E3: gate E3 done" || MARK "block E3: synth3_gate.py FAILED"
