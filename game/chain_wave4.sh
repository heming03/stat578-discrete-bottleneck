#!/usr/bin/env bash
# Wave 4 chain (2026-11-21): waits for chain_wave3.sh (block DR), then block OPT: the ten 200-epoch runs of jobs_opt1.txt (EPOCHS=200: gradient logs and checkpoints at epochs 20, 50, 100, 200), the backbone probes of the
# 40 checkpoints of names_opt1.txt (from the dev copy of the code, results written here), opt_gate.py.  GPU 3 only, nice 19, one run at a time.  Marker "gate OPT done" in chain_wave4.log.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MAIN="$(pwd)"
MARK() { echo "$(date)  $*" >> chain_wave4.log; }
MARK "wave 4: waiting for chain_wave3.sh"
while pgrep -f "bash chain_wave3.sh" > /dev/null; do sleep 60; done
MARK "block OPT: queue jobs_opt1.txt (200 epochs)"
EPOCHS=200 bash queue.sh jobs_opt1.txt >> queue_opt1.log 2>&1
MARK "block OPT: backbone probes of the early checkpoints"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  run="${name%_e*}"; ep="${name##*_e}"
  [ -f "runs_core/$name/backbone_probes.json" ] && continue
  [ -f "runs/$run/game_e$ep.pt" ] || { MARK "$name: no checkpoint, skipped"; continue; }
  mkdir -p "runs_core/$name"
  nice -n 19 python backbone_probes.py --ckpt "runs/$run/game_e$ep.pt" --out "runs_core/$name/backbone_probes.json" --workers 8 < /dev/null >> chain_wave4_probes.log 2>&1 || MARK "$name FAILED"
done < names_opt1.txt
python opt_gate.py > runs_core/opt_report.txt 2>&1 && MARK "block OPT: gate OPT done" || MARK "block OPT: opt_gate.py FAILED"
