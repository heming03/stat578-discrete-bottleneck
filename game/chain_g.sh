#!/usr/bin/env bash
# Block G (the five-seed table): when block H (chain_h.sh) has completely finished, train the fifteen runs of jobs_g1.txt (queue.sh), evaluate them
# with the validated protocol (run_core_eval.sh) and rebuild the tables of the channel-by-augmentation experiment (interaction_analysis.py, which
# reads every seed that exists).  Server only.  GPU 3 only, nice 19, one run at a time.
set -uo pipefail
cd "$(dirname "$0")"
while pgrep -f "chain_h.sh" > /dev/null; do sleep 60; done
echo "$(date)  block G: block H chain has ended; queue jobs_g1.txt"
bash queue.sh jobs_g1.txt >> queue_g1.log 2>&1
echo "$(date)  block G: training finished; evaluation"
bash run_core_eval.sh names_g1.txt >> core_eval_g1.log 2>&1
python interaction_analysis.py > runs_core/interaction_report_g1.txt 2>&1 && echo "$(date)  block G: five-seed tables done  gate G done" || echo "$(date)  block G: interaction_analysis.py FAILED"
