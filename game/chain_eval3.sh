#!/usr/bin/env bash
# Block BC (report/REPORT_NOTES.md, "Pre-registration, block BC"): the backbone probes of the 15 checkpoints of names_bc1.txt, then bc_gate.py   (marker "gate BC done")
# One evaluation at a time: it starts only after chain_eval2.sh has ended.  backbone_probes.py runs from the dev copy of the code (as in chain_eval2.sh), results are written here.
# GPU 3 only (CUDA_VISIBLE_DEVICES is inherited from the shell that starts this script), nice 19.
set -uo pipefail
cd "$(dirname "$0")"
MAIN="$(pwd)"
LOG=chain_eval3.log
MARK() { echo "$(date)  $*" >> "$LOG"; }
MARK "block BC: waiting for chain_eval2.sh to end"
while pgrep -f "bash chain_eval2.sh" > /dev/null; do sleep 60; done
MARK "block BC: backbone probes"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "runs_core/$name/backbone_probes.json" ] && continue
  [ -f "runs/$name/game.pt" ] || { MARK "$name: no checkpoint, skipped"; continue; }
  mkdir -p "runs_core/$name"
  MARK "backbone probes $name"
  (cd ../../final_project_dev/game && nice -n 19 python backbone_probes.py --ckpt "$MAIN/runs/$name/game.pt" --out "$MAIN/runs_core/$name/backbone_probes.json" --workers 8 < /dev/null) >> "$LOG" 2>&1 || MARK "$name FAILED"
done < names_bc1.txt
python bc_gate.py > runs_core/bc_report.txt 2>&1 && MARK "block BC: gate BC done" || MARK "block BC: bc_gate.py FAILED"
