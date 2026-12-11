#!/usr/bin/env bash
# Block H (SimCLR with a 7-bit bottleneck): when block F (chain_f.sh) has completely finished, train the nine SimCLR runs (queue_simclr.sh),
# evaluate them and apply the pre-registered rules (simclr_gate.py).  Server only.  GPU 3 only, nice 19, one run at a time.
set -uo pipefail
cd "$(dirname "$0")"
while pgrep -f "chain_f.sh" > /dev/null; do sleep 60; done
echo "$(date)  block H: block F chain has ended; queue jobs_h1.txt"
bash queue_simclr.sh jobs_h1.txt >> queue_h1.log 2>&1
echo "$(date)  block H: training finished; evaluation"
bash run_simclr_eval.sh names_h1.txt >> simclr_eval_h1.log 2>&1
python simclr_gate.py > runs_core/simclr_report.txt 2>&1 && echo "$(date)  block H: gate H done" || echo "$(date)  block H: simclr_gate.py FAILED"
