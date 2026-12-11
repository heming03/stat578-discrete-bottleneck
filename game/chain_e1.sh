#!/usr/bin/env bash
# Block E1 (colour-only policy): when the four trainings (queue.sh jobs_e1.txt) and the evaluation of the existing checkpoints
# (run_core_eval.sh core_names_e1a.txt) are done, evaluate the colour-only checkpoints on all three view policies and apply the
# pre-registered rules of block E mechanically (exchange_analysis.py).  Server only.  GPU 3 only, nice 19.
set -uo pipefail
cd "$(dirname "$0")"
while pgrep -f "queue.sh jobs_e1.txt" > /dev/null; do sleep 60; done
while pgrep -f "run_core_eval.sh core_names_e1a.txt" > /dev/null; do sleep 30; done
echo "$(date)  block E1: trainings and the first evaluation finished; evaluating the colour-only checkpoints"
EVAL_AUG=all bash run_core_eval.sh core_names_e1b.txt >> core_eval_e1b.log 2>&1
echo "$(date)  block E1: evaluation of the colour-only checkpoints finished"
if [ -f exchange_analysis.py ]; then
  nice -n 19 python exchange_analysis.py > runs_core/exchange_report.txt 2>&1 && echo "$(date)  block E1: exchange analysis done (runs_core/exchange_report.txt)  gate E done" || echo "$(date)  block E1: exchange_analysis.py FAILED"
else
  echo "$(date)  block E1: exchange_analysis.py missing; run it by hand"
fi
