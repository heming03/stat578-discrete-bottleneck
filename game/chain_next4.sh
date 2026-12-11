#!/usr/bin/env bash
# Fourth version of the master chain (2026-11-21).  Heming's extended protocol removes the multi-agent population block C from the active queue (its code and its earlier
# results stay; no new GPU time).  chain_next3.sh is stopped (its running block-T queue keeps running); this chain waits for that queue, then runs
# the T evaluation and gate -> H -> G, with the same markers in the same log (chain_next.log).  GPU 3 only, nice 19, one run at a time.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_next.log; }
MARK "master chain (fourth version, no block C): waiting for the block T queue"
while pgrep -f "queue.sh jobs_t1.txt" > /dev/null; do sleep 30; done
MARK "master chain (fourth version): the block T queue has ended"
bash run_tag_eval.sh names_t1.txt >> tag_eval_t1.log 2>&1
python tag_gate2.py > runs_core/tag2_report.txt 2>&1 && MARK "block T: gate T done" || MARK "block T: tag_gate2.py FAILED"
MARK "block H: queue jobs_h1.txt"
bash queue_simclr.sh jobs_h1.txt >> queue_h1.log 2>&1
bash run_simclr_eval.sh names_h1.txt >> simclr_eval_h1.log 2>&1
python simclr_gate.py > runs_core/simclr_report.txt 2>&1 && MARK "block H: gate H done" || MARK "block H: simclr_gate.py FAILED"
MARK "block G: queue jobs_g1.txt"
bash queue.sh jobs_g1.txt >> queue_g1.log 2>&1
bash run_core_eval.sh names_g1.txt >> core_eval_g1.log 2>&1
python interaction_analysis.py > runs_core/interaction_report_g1.txt 2>&1 && MARK "block G: five-seed tables done  gate G done" || MARK "block G: interaction_analysis.py FAILED"
MARK "master chain (fourth version): finished (block C is not run)"
