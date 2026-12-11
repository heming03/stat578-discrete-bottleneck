#!/usr/bin/env bash
# Block E6 (the channel-by-augmentation interaction in a world where the class factor can be taken; MECHANISM_EXPERIMENTS.md): the 70 runs of jobs_s_e6.txt, then synth6_gate.py (marker "gate E6 done" in
# chain_synth6.log).  Beside the CIFAR chains on GPU 3 (small runs, nice 19, one at a time, 3 CPU threads).  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth6.log; }
MARK "block E6: queue jobs_s_e6.txt"
OMP_NUM_THREADS=3 bash queue_synth.sh jobs_s_e6.txt >> queue_s_e6.log 2>&1
python synth6_gate.py > runs_core/synth6_report.txt 2>&1 && MARK "block E6: gate E6 done" || MARK "block E6: synth6_gate.py FAILED"
