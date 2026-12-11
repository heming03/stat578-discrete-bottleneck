#!/usr/bin/env bash
# Block F (planted shared tag): when block E (training queue and its chain) has completely finished, stage the new code from the dev copy
# (tested there; block E never runs on it), train the tagged runs, evaluate them and apply the pre-registered rules (tag_gate.py).
# Server only.  GPU 3 only, nice 19, one run at a time.
set -uo pipefail
cd "$(dirname "$0")"
while pgrep -f "queue.sh jobs_e1.txt" > /dev/null; do sleep 60; done
until grep -qE "gate E done|FAILED|missing" chain_e1.log 2>/dev/null; do sleep 30; done
DEV="../../final_project_dev/game"
for f in tagdata.py cifar_data.py train_game.py readouts.py attributes.py tag_analysis.py tests.py tests_tag.py; do cp "$DEV/$f" "./$f"; done
echo "$(date)  block F: code staged from the dev copy"
python tests_tag.py > tests_tag.log 2>&1 || { echo "$(date)  block F: tests_tag.py FAILED (tests_tag.log); stopping"; exit 1; }
echo "$(date)  block F: queue jobs_f1.txt"
bash queue.sh jobs_f1.txt >> queue_f1.log 2>&1
echo "$(date)  block F: training finished; tag evaluation"
bash run_tag_eval.sh names_f1.txt >> tag_eval_f1.log 2>&1
python tag_gate.py > runs_core/tag_report.txt 2>&1 && echo "$(date)  block F: gate F done" || echo "$(date)  block F: tag_gate.py FAILED"
