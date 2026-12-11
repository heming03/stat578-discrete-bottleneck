#!/usr/bin/env bash
# Block E4 (the exchange rate between the colour's information and the background's visibility; MECHANISM_EXPERIMENTS.md): waits for chain_synth3.sh (block E3), then the 105 runs of jobs_s_e4.txt, then
# synth4_gate.py (marker "gate E4 done" in chain_synth4.log).  Runs beside the CIFAR master chain on GPU 3 (small runs, nice 19, one at a time); probes on the CPU with 3 threads.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth4.log; }
MARK "block E4: waiting for chain_synth3.sh"
while pgrep -f "bash chain_synth3.sh" > /dev/null; do sleep 60; done
MARK "block E4: queue jobs_s_e4.txt"
OMP_NUM_THREADS=3 bash queue_synth.sh jobs_s_e4.txt >> queue_s_e4.log 2>&1
python synth4_gate.py > runs_core/synth4_report.txt 2>&1 && MARK "block E4: gate E4 done" || MARK "block E4: synth4_gate.py FAILED"
