#!/usr/bin/env bash
# Block E2 (a background-contrast dose-response and a second world; MECHANISM_EXPERIMENTS.md): the 64 runs of jobs_s_e2.txt, the manipulation check on the untrained Sender (CPU), then synth2_gate.py
# (marker "gate E2 done" in chain_synth2.log).  Runs beside the CIFAR master chain on GPU 3 (small runs, nice 19, one at a time); the probes run on the CPU with 3 threads.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_synth2.log; }
MARK "block E2: queue jobs_s_e2.txt"
OMP_NUM_THREADS=3 bash queue_synth.sh jobs_s_e2.txt >> queue_s_e2.log 2>&1
MARK "block E2: accessibility check (untrained Sender, CPU)"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 nice -n 19 python synth_accessibility.py --runs runs_synth/syn_cs_V4_s{0..4} runs_synth/syn2_cs_V4_c{50,25,10,05}_s{0..4} --out runs_synth/accessibility_e2.json >> chain_synth2.log 2>&1 || MARK "block E2: synth_accessibility.py FAILED"
python synth2_gate.py > runs_core/synth2_report.txt 2>&1 && MARK "block E2: gate E2 done" || MARK "block E2: synth2_gate.py FAILED"
