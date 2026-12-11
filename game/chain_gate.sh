#!/usr/bin/env bash
# After the validated core evaluation of block D1 has finished: the interaction tables and the pre-registered gate, mechanically.
#     CUDA_VISIBLE_DEVICES= setsid nohup bash chain_gate.sh > chain_gate.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
until grep -q "core eval done: core_names_d1.txt" core_eval_d1.log 2>/dev/null; do sleep 120; done
echo "$(date)  evaluation of block D1 finished: running interaction_analysis.py and gate.py"
python interaction_analysis.py > runs_core/interaction_report.txt 2>&1
python gate.py > runs_core/gate_report.txt 2>&1
echo "$(date)  gate done"
