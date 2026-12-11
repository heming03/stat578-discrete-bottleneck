#!/usr/bin/env bash
# Continuation of chain_next.sh, replaced on 2026-11-20 (~17:10 UTC) to insert block T (the confirmatory replication of the planted shared tag) after block X.
# It waits for the block L queue that chain_next.sh had started (that queue keeps running), then: gate L -> X -> T -> C -> H -> G, GPU 3 only, nice 19, one run at
# a time.  Same log (chain_next.log), same markers ("gate L done", "gate X done", "gate T done", "gate C done", "gate H done", "gate G done").  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_next.log; }
while pgrep -f "queue_simclr.sh jobs_l1.txt" > /dev/null; do sleep 30; done
MARK "master chain (continued): the block L queue has ended"
python ladder_gate.py > runs_core/ladder_report.txt 2>&1 && MARK "block L: gate L done" || MARK "block L: ladder_gate.py FAILED"
MARK "block X: queue jobs_x1.txt"
bash queue.sh jobs_x1.txt >> queue_x1.log 2>&1
bash run_x_floors.sh >> x_floors.log 2>&1
bash run_core_eval.sh names_x1.txt >> core_eval_x1.log 2>&1
python het_gate.py > runs_core/het_report.txt 2>&1 && MARK "block X: gate X done" || MARK "block X: het_gate.py FAILED"
MARK "block T: queue jobs_t1.txt"
bash queue.sh jobs_t1.txt >> queue_t1.log 2>&1
bash run_tag_eval.sh names_t1.txt >> tag_eval_t1.log 2>&1
python tag_gate2.py > runs_core/tag2_report.txt 2>&1 && MARK "block T: gate T done" || MARK "block T: tag_gate2.py FAILED"
MARK "block C: queue jobs_p1.txt"
bash queue_pop.sh jobs_p1.txt >> queue_p1.log 2>&1
bash run_pop_eval.sh >> pop_eval.log 2>&1
python pop_gate.py > runs_core/pop_report.txt 2>&1 && MARK "block C: gate C done" || MARK "block C: pop_gate.py FAILED"
MARK "block H: queue jobs_h1.txt"
bash queue_simclr.sh jobs_h1.txt >> queue_h1.log 2>&1
bash run_simclr_eval.sh names_h1.txt >> simclr_eval_h1.log 2>&1
python simclr_gate.py > runs_core/simclr_report.txt 2>&1 && MARK "block H: gate H done" || MARK "block H: simclr_gate.py FAILED"
MARK "block G: queue jobs_g1.txt"
bash queue.sh jobs_g1.txt >> queue_g1.log 2>&1
bash run_core_eval.sh names_g1.txt >> core_eval_g1.log 2>&1
python interaction_analysis.py > runs_core/interaction_report_g1.txt 2>&1 && MARK "block G: five-seed tables done  gate G done" || MARK "block G: interaction_analysis.py FAILED"
