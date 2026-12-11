#!/usr/bin/env bash
# Block MQ (matched quality): backbone probes of the ten relaxed checkpoints (names_mq1.txt), then mq_gate.py (marker "gate MQ done" in chain_mq.log).  Evaluation only, GPU 3, nice 19.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*" >> chain_mq.log; }
MARK "block MQ: backbone probes of the relaxed checkpoints"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "runs_core/$name/backbone_probes.json" ] && continue
  [ -f "runs/$name/game.pt" ] || { MARK "$name: no checkpoint, skipped"; continue; }
  mkdir -p "runs_core/$name"
  nice -n 19 python backbone_probes.py --ckpt "runs/$name/game.pt" --out "runs_core/$name/backbone_probes.json" --workers 8 < /dev/null >> chain_mq_probes.log 2>&1 || MARK "$name FAILED"
done < names_mq1.txt
python mq_gate.py > runs_core/mq_report.txt 2>&1 && MARK "block MQ: gate MQ done" || MARK "block MQ: mq_gate.py FAILED"
