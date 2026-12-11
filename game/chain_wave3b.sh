#!/usr/bin/env bash
# Wave 3b chain (2026-11-21): waits for chain_wave2.sh (block L2), then block F1 (the capacity profile of SimCLR with a quantised projection): the 12 runs of jobs_f1.txt, the backbone probes of the 24 runs of
# names_f1.txt, f1_gate.py.  chain_wave3.sh (block DR) waits for this chain.  GPU 3 only, nice 19, one run at a time.  Marker "gate F1 done" in chain_wave3b.log.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_wave3b.log; }
MARK "wave 3b: waiting for chain_wave2.sh"
while pgrep -f "bash chain_wave2.sh" > /dev/null; do sleep 60; done
MARK "block F1: queue jobs_f1.txt"
bash queue_simclr.sh jobs_f1.txt >> queue_f1b.log 2>&1
MARK "block F1: backbone probes"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "runs_core/$name/backbone_probes.json" ] && continue
  [ -f "runs/$name/game.pt" ] || { MARK "$name: no checkpoint, skipped"; continue; }
  mkdir -p "runs_core/$name"
  nice -n 19 python backbone_probes.py --ckpt "runs/$name/game.pt" --out "runs_core/$name/backbone_probes.json" --workers 8 < /dev/null >> chain_wave3b_probes.log 2>&1 || MARK "$name FAILED"
done < names_f1.txt
python f1_gate.py > runs_core/f1_report.txt 2>&1 && MARK "block F1: gate F1 done" || MARK "block F1: f1_gate.py FAILED"
