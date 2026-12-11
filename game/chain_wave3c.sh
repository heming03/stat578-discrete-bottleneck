#!/usr/bin/env bash
# Wave 3c chain (2026-11-21): waits for chain_wave3b.sh (block F1), then block T9 (does a clean shared tag win against the shared colour under crop-only augmentation?): the 4 runs of jobs_t9.txt, the tag analysis of
# names_t9.txt, tag_gate3.py.  chain_wave3.sh (block DR) waits for this chain.  GPU 3 only, nice 19, one run at a time.  Marker "gate T9 done" in chain_wave3c.log.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_wave3c.log; }
MARK "wave 3c: waiting for chain_wave3b.sh"
sleep 90
while pgrep -f "bash chain_wave3b.sh" > /dev/null; do sleep 60; done
MARK "block T9: queue jobs_t9.txt"
bash queue.sh jobs_t9.txt >> queue_t9.log 2>&1
bash run_tag_eval.sh names_t9.txt >> tag_eval_t9.log 2>&1
python tag_gate3.py > runs_core/tag3_report.txt 2>&1 && MARK "block T9: gate T9 done" || MARK "block T9: tag_gate3.py FAILED"
