#!/usr/bin/env bash
# Pilot of block E7 (MECHANISM_EXPERIMENTS.md, "Pilot for block E7"): the 44 runs of jobs_s_e7p.txt, no gate (the pilot tests nothing; marker "pilot E7 done" in chain_synth7p.log).
# Beside the CIFAR chains on GPU 3 (small runs, nice 19, one at a time, 3 CPU threads).  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth7p.log; }
MARK "pilot E7: queue jobs_s_e7p.txt"
OMP_NUM_THREADS=3 bash queue_synth.sh jobs_s_e7p.txt >> queue_s_e7p.log 2>&1
MARK "pilot E7: pilot E7 done"
