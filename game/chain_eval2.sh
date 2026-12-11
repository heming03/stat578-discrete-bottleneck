#!/usr/bin/env bash
# Evaluation-only chain, run beside the training queue (nice 19, GPU 3, one evaluation at a time; it adds no GPU occupation of its own beyond the training window):
#   B  the backbone side of the information ledger: backbone_probes.py for the 24 checkpoints of names_b1.txt and the untrained floors, then bp_gate.py  (marker "gate B done")
#   R  the matched soft-versus-hard evaluation of the relaxed checkpoints (attributes.py --core: the same critic and the same candidates for the test-time hard message and the
#      training-pass soft message of ONE checkpoint)                                                                                                  (marker "gate R done")
# backbone_probes.py runs from the dev copy of the code (so that the staging of new files into this directory by the master chain can never interfere); results are written here.
set -uo pipefail
cd "$(dirname "$0")"
MAIN="$(pwd)"
LOG=chain_eval2.log
MARK() { echo "$(date)  $*" >> "$LOG"; }
MARK "block B: backbone probes"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "runs_core/$name/backbone_probes.json" ] && continue
  [ -f "runs/$name/game.pt" ] || { MARK "$name: no checkpoint, skipped"; continue; }
  mkdir -p "runs_core/$name"
  MARK "backbone probes $name"
  (cd ../../final_project_dev/game && nice -n 19 python backbone_probes.py --ckpt "$MAIN/runs/$name/game.pt" --out "$MAIN/runs_core/$name/backbone_probes.json" --workers 8 < /dev/null) >> "$LOG" 2>&1 || MARK "$name FAILED"
done < names_b1.txt
for s in 0 1; do
  if [ ! -f "runs_core/floor_s$s/backbone_probes.json" ]; then
    mkdir -p "runs_core/floor_s$s"
    MARK "backbone probes untrained floor $s"
    (cd ../../final_project_dev/game && nice -n 19 python backbone_probes.py --untrained --seed "$s" --out "$MAIN/runs_core/floor_s$s/backbone_probes.json" --workers 8 < /dev/null) >> "$LOG" 2>&1 || MARK "floor $s FAILED"
  fi
done
python bp_gate.py > runs_core/bp_report.txt 2>&1 && MARK "block B: gate B done" || MARK "block B: bp_gate.py FAILED"
MARK "matched soft-versus-hard evaluation of the relaxed checkpoints"
EVAL_AUG=full bash run_core_eval.sh core_names_relaxed.txt >> core_eval_relaxed.log 2>&1
MARK "relaxed evaluation done  gate R done"
