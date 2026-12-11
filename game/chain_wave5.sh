#!/usr/bin/env bash
# Wave 5 chain (2026-11-21): waits for chain_wave4.sh (block OPT, the last block of the queue), then block K100: the untrained-backbone read-out of CIFAR-100 for seed 2, the 12 runs of jobs_k100.txt, k100_gate.py.
# GPU 3 only, nice 19, one run at a time.  Marker "gate K100 done" in chain_wave5.log.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_wave5.log; }
MARK "wave 5: waiting for chain_wave4.sh"
while pgrep -f "bash chain_wave4.sh" > /dev/null; do sleep 60; done
MARK "block K100: untrained read-out of CIFAR-100, seed 2"
[ -f runs/c100_floor_s2/readouts.json ] || nice -n 19 python readouts.py --untrained --seed 2 --dataset cifar100 --out runs/c100_floor_s2/readouts.json < /dev/null >> chain_wave5.log 2>&1
MARK "block K100: queue jobs_k100.txt"
bash queue.sh jobs_k100.txt >> queue_k100.log 2>&1
python k100_gate.py > runs_core/k100_report.txt 2>&1 && MARK "block K100: gate K100 done" || MARK "block K100: k100_gate.py FAILED"
