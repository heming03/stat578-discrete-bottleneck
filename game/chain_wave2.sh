#!/usr/bin/env bash
# Wave 2 chain (2026-11-21): waits for the master chain (chain_next4.sh: T, H, G) to end, then block L2 (the complete factorial of the ladder).  GPU 3 only, nice 19, one run at a time.
# Marker "gate L2 done" in chain_wave2.log.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_wave2.log; }
MARK "wave 2: waiting for the master chain (chain_next4.sh)"
while pgrep -f "bash chain_next4.sh" > /dev/null; do sleep 60; done
MARK "block L2: queue jobs_l2.txt"
bash queue_simclr.sh jobs_l2.txt >> queue_l2.log 2>&1
python ladder2_gate.py > runs_core/ladder2_report.txt 2>&1 && MARK "block L2: gate L2 done" || MARK "block L2: ladder2_gate.py FAILED"
