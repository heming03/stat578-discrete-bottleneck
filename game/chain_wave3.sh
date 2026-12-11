#!/usr/bin/env bash
# Wave 3 chain (2026-11-21; revised: it now also waits for chain_wave3b.sh, block F1, which runs first): waits for chain_wave2.sh (block L2, which itself waits for the master chain), chain_wave3b.sh (block F1) and chain_wave3c.sh (block T9), then block DR (dose-response of the augmentation on CIFAR-10):
# the model-free shared bits of the eight policies, the 32 runs of jobs_dr1.txt, dose_gate.py.  GPU 3 only, nice 19, one run at a time.  Marker "gate DR done" in chain_wave3.log.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_wave3.log; }
MARK "wave 3: waiting for chain_wave2.sh, chain_wave3b.sh and chain_wave3c.sh"
sleep 120
while pgrep -f "bash chain_wave2.sh" > /dev/null || pgrep -f "bash chain_wave3b.sh" > /dev/null || pgrep -f "bash chain_wave3c.sh" > /dev/null; do sleep 60; done
MARK "block DR: model-free shared bits of the eight policies"
nice -n 19 python view_shared_info.py --policies full,crop,color,jit0.25,jit0.5,jit2,cs0.5,cs0.8 --out runs_core/view_shared_info_dose.json >> view_shared_info_dose.log 2>&1 < /dev/null
MARK "block DR: queue jobs_dr1.txt"
bash queue.sh jobs_dr1.txt >> queue_dr1.log 2>&1
python dose_gate.py > runs_core/dose_report.txt 2>&1 && MARK "block DR: gate DR done" || MARK "block DR: dose_gate.py FAILED"
