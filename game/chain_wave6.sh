#!/usr/bin/env bash
# Wave 6 chain (2026-11-22): block F2 (the temperature-matched replication of block F1): the 21 runs of jobs_f2.txt, the backbone probes of the 24 runs of names_f2.txt, f2_gate.py.
# Runs beside the CIFAR chains of waves 3-5 on GPU 3 (nice 19, one run at a time; the GPU is shared with whichever of blocks DR, OPT, K100 is training).  Marker "gate F2 done" in chain_wave6.log.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_wave6.log; }
MARK "wave 6: block F2: queue jobs_f2.txt"
bash queue_simclr.sh jobs_f2.txt >> queue_f2.log 2>&1
MARK "block F2: backbone probes"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "runs_core/$name/backbone_probes.json" ] && continue
  [ -f "runs/$name/game.pt" ] || { MARK "$name: no checkpoint, skipped"; continue; }
  mkdir -p "runs_core/$name"
  nice -n 19 python backbone_probes.py --ckpt "runs/$name/game.pt" --out "runs_core/$name/backbone_probes.json" --workers 8 < /dev/null >> chain_wave6_probes.log 2>&1 || MARK "$name FAILED"
done < names_f2.txt
python f2_gate.py > runs_core/f2_report.txt 2>&1 && MARK "block F2: gate F2 done" || MARK "block F2: f2_gate.py FAILED"
