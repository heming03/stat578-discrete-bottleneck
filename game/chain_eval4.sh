#!/usr/bin/env bash
# Block BC, seed-robustness add-on (see names_bc2.txt): after block G has ended (marker "gate G done" in chain_next.log) and chain_eval3.sh is gone, the backbone probes of the 15
# checkpoints of names_bc2.txt, then bc_gate.py --seeds5 (the same three rules with five seeds in every cell; marker "gate BC5 done").  The verdict of block BC itself is not touched.
# One evaluation at a time, GPU 3 only (CUDA_VISIBLE_DEVICES is inherited from the shell that starts this script), nice 19; backbone_probes.py runs from the dev copy of the code.
set -uo pipefail
cd "$(dirname "$0")"
MAIN="$(pwd)"
LOG=chain_eval4.log
MARK() { echo "$(date)  $*" >> "$LOG"; }
MARK "block BC5: waiting for block G to end"
until grep -qE "gate G done|interaction_analysis.py FAILED" chain_next.log 2>/dev/null; do sleep 120; done
while pgrep -f "bash chain_eval3.sh" > /dev/null; do sleep 60; done
MARK "block BC5: backbone probes"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "runs_core/$name/backbone_probes.json" ] && continue
  [ -f "runs/$name/game.pt" ] || { MARK "$name: no checkpoint, skipped"; continue; }
  mkdir -p "runs_core/$name"
  MARK "backbone probes $name"
  (cd ../../final_project_dev/game && nice -n 19 python backbone_probes.py --ckpt "$MAIN/runs/$name/game.pt" --out "$MAIN/runs_core/$name/backbone_probes.json" --workers 8 < /dev/null) >> "$LOG" 2>&1 || MARK "$name FAILED"
done < names_bc2.txt
python bc_gate.py --seeds5 > runs_core/bc5_report.txt 2>&1 && MARK "block BC5: gate BC5 done" || MARK "block BC5: bc_gate.py FAILED"
