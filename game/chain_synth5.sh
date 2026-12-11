#!/usr/bin/env bash
# Block E5 (the class factor against invisible or uninformative competitors; MECHANISM_EXPERIMENTS.md): waits for chain_synth4.sh (block E4), then the 60 runs of jobs_s_e5.txt, the manipulation/prediction input
# (the untrained Sender's feature-variance shares of the V = 4 runs, CPU), then synth5_gate.py (marker "gate E5 done" in chain_synth5.log).  Beside the CIFAR master chain on GPU 3 (small runs, nice 19, one
# at a time); probes on the CPU with 3 threads.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth5.log; }
MARK "block E5: waiting for chain_synth4.sh"
while pgrep -f "bash chain_synth4.sh" > /dev/null; do sleep 60; done
MARK "block E5: queue jobs_s_e5.txt"
OMP_NUM_THREADS=3 bash queue_synth.sh jobs_s_e5.txt >> queue_s_e5.log 2>&1
MARK "block E5: accessibility check (untrained Sender, CPU)"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 nice -n 19 python synth_accessibility.py --runs runs_synth/syn5_V4_c{100,10,05,03,02,01}_s{10..14} --out runs_synth/accessibility_e5.json >> chain_synth5.log 2>&1 || MARK "block E5: synth_accessibility.py FAILED"
python synth5_gate.py > runs_core/synth5_report.txt 2>&1 && MARK "block E5: gate E5 done" || MARK "block E5: synth5_gate.py FAILED"
