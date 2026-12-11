#!/usr/bin/env bash
# Waits for the block-D1 training queue to finish, then runs the validated core evaluation of its checkpoints (no manual step).
#     CUDA_VISIBLE_DEVICES=3 setsid nohup bash chain_d1_eval.sh > core_eval_d1.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
until grep -q "queue done: jobs_d1.txt" queue_d1.log 2>/dev/null; do sleep 120; done
echo "$(date)  block D1 training finished; waiting for the first core evaluation"
until grep -q "core eval done: core_names.txt" core_eval.log 2>/dev/null; do sleep 60; done
bash run_core_eval.sh core_names_d1.txt
